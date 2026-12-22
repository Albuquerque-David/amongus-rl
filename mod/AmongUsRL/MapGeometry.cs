// Map geometry. READ-ONLY: measures the walkable area with the game's own physics and lists rooms, doors and spawn points.
//
// Walkable area = where the local player's body does NOT touch a solid collider (no triggers) of the layers its own layer collides with (Unity's collision matrix). It is
// the same computation the game does when moving the player. Open doors do not block (their collider only turns on when they close): measure with the doors open.
// Python asks for the metadata (`meta`) and then for the grid rows in batches (`rows`), so the game does not freeze on a single call.
// The data derives from the Innersloth map artwork: it stays local only (the repository has just the generator).
using System;
using System.Collections.Generic;
using System.Text.Json;
using UnityEngine;

namespace AmongUsRL;

internal static class Geo
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    private static PlayerControl? Me() => PlayerControl.LocalPlayer;

    /// <summary>Mask of the layers the player's layer collides with.</summary>
    private static int BodyMask(PlayerControl pc)
    {
        int layer = pc.gameObject.layer, mask = 0;
        for (int i = 0; i < 32; i++) if (!Physics2D.GetIgnoreLayerCollision(layer, i)) mask |= 1 << i;
        return mask;
    }

    /// <summary>Player body: (circle?, radius or half-width/half-height, offset relative to the player's position).</summary>
    private static (bool circle, Vector2 half, Vector2 offset)? Body(PlayerControl pc)
    {
        var col = pc.GetComponent<Collider2D>() ?? pc.GetComponentInChildren<Collider2D>();
        if (col == null) return null;
        var b = col.bounds;
        // The state position is GetTruePosition(), which does NOT coincide with the collider's centre (the game adds the offset without the player's scale): the difference is measured here.
        var off = (Vector2)b.center - pc.GetTruePosition();
        var circle = col.TryCast<CircleCollider2D>() != null;
        return (circle, new Vector2(b.extents.x, b.extents.y), off);
    }

    private static object? Rect(Collider2D? c) => c == null ? null : new { min = new[] { c.bounds.min.x, c.bounds.min.y }, max = new[] { c.bounds.max.x, c.bounds.max.y } };

    /// <summary>Outline in world coordinates: box (4 corners), polygon (paths) or the bounds rectangle.</summary>
    private static List<float[][]> Outline(Collider2D? c)
    {
        var paths = new List<float[][]>();
        if (c == null) return paths;
        try
        {
            var poly = c.TryCast<PolygonCollider2D>();
            if (poly != null)
            {
                for (int i = 0; i < poly.pathCount; i++)
                {
                    var pts = poly.GetPath(i);
                    var list = new List<float[]>();
                    foreach (var p in pts)
                    {
                        var w = c.transform.TransformPoint(new Vector3(p.x + poly.offset.x, p.y + poly.offset.y, 0f));
                        list.Add(new[] { w.x, w.y });
                    }
                    paths.Add(list.ToArray());
                }
                return paths;
            }
            var box = c.TryCast<BoxCollider2D>();
            if (box != null)
            {
                var hx = box.size.x / 2f; var hy = box.size.y / 2f; var o = box.offset;
                var corners = new[] { new Vector2(-hx, -hy), new Vector2(hx, -hy), new Vector2(hx, hy), new Vector2(-hx, hy) };
                var list = new List<float[]>();
                foreach (var k in corners) { var w = c.transform.TransformPoint(new Vector3(o.x + k.x, o.y + k.y, 0f)); list.Add(new[] { w.x, w.y }); }
                paths.Add(list.ToArray());
                return paths;
            }
        }
        catch { }
        var bb = c.bounds;
        paths.Add(new[] { new[] { bb.min.x, bb.min.y }, new[] { bb.max.x, bb.min.y }, new[] { bb.max.x, bb.max.y }, new[] { bb.min.x, bb.max.y } });
        return paths;
    }

    /// <summary>Map metadata: bounds, player body, rooms, doors, spawn points.</summary>
    internal static string Meta()
    {
        var ship = ShipStatus.Instance;
        var pc = Me();
        if (ship == null || pc == null) return JsonSerializer.Serialize(new { type = "map_geometry", error = "no match in progress (ShipStatus/local player missing)" });
        var log = Plugin.Instance.Log;

        // Bounds: union of the map's colliders, with a margin.
        Bounds? all = null;
        foreach (var c in ship.GetComponentsInChildren<Collider2D>())
        {
            if (c == null || !c.enabled) continue;
            all = all == null ? c.bounds : Merge(all.Value, c.bounds);
        }
        var bounds = all ?? new Bounds(Vector3.zero, new Vector3(60, 40, 0));
        var body = Body(pc);

        // Outer limit (the "starfield": a huge rectangular outline around the ship). The GHOST goes through walls and furniture and only finds this limit; measured in the game: it stops
        // at the edge minus the body radius. The state position is the collider's centre minus `offset`, so the limits in state position are [min + half - offset, max - half - offset].
        Collider2D? outer = null;
        float outerArea = 0f;
        foreach (var c in ship.GetComponentsInChildren<Collider2D>())
        {
            if (c == null || !c.enabled || c.isTrigger || c.TryCast<EdgeCollider2D>() == null) continue;
            var area = c.bounds.size.x * c.bounds.size.y;
            if (area > outerArea) { outerArea = area; outer = c; }
        }
        object? ghostBounds = null;
        if (outer != null && body != null)
        {
            var ob = outer.bounds; var h = body.Value.half; var o = body.Value.offset;
            ghostBounds = new { min = new[] { ob.min.x + h.x - o.x, ob.min.y + h.y - o.y }, max = new[] { ob.max.x - h.x - o.x, ob.max.y - h.y - o.y } };
        }

        var rooms = new List<object>();
        try
        {
            foreach (var r in ship.AllRooms)
                rooms.Add(new { id = Try(() => r.RoomId.ToString()), area = Outline(Try(() => r.roomArea)), bounds = Rect(Try(() => r.roomArea)) });
        }
        catch (Exception e) { log.LogWarning($"[geo] rooms: {e.Message}"); }

        var doors = new List<object>();
        try
        {
            foreach (var d in ship.AllDoors)
                doors.Add(new { id = Try(() => d.Id), room = Try(() => d.Room.ToString()), open = Try(() => d.IsOpen), bounds = Rect(Try(() => d.GetComponentInChildren<Collider2D>())),
                                pos = new[] { d.transform.position.x, d.transform.position.y } });
        }
        catch (Exception e) { log.LogWarning($"[geo] doors: {e.Message}"); }

        var opts = GameOptionsManager.Instance?.currentNormalGameOptions;
        return JsonSerializer.Serialize(new
        {
            type = "map_geometry",
            map = Try(() => ship.Type.ToString()),
            map_id = opts != null ? (int?)opts.MapId : null,
            bounds = new { min = new[] { bounds.min.x - 1f, bounds.min.y - 1f }, max = new[] { bounds.max.x + 1f, bounds.max.y + 1f } },
            body = body == null ? null : new { circle = body.Value.circle, half = new[] { body.Value.half.x, body.Value.half.y }, offset = new[] { body.Value.offset.x, body.Value.offset.y } },
            outer = Rect(outer), outer_name = outer != null ? outer.gameObject.name : null, ghost_bounds = ghostBounds,
            body_mask = BodyMask(pc),
            body_colliders = BodyColliders(pc),
            layers = LayerStats(ship, pc),
            ship_only_mask = Try(() => Constants.ShipOnlyMask),
            ship_and_objects_mask = Try(() => Constants.ShipAndObjectsMask),
            player_pos = new[] { pc.transform.position.x, pc.transform.position.y },
            player_speed = Try(() => pc.MyPhysics.TrueSpeed),
            map_scale = Try(() => ship.MapScale),
            spawn = new
            {
                initial = Try(() => new[] { ship.InitialSpawnCenter.x, ship.InitialSpawnCenter.y }),
                meeting = Try(() => new[] { ship.MeetingSpawnCenter.x, ship.MeetingSpawnCenter.y }),
                meeting2 = Try(() => new[] { ship.MeetingSpawnCenter2.x, ship.MeetingSpawnCenter2.y }),
                radius = Try(() => ship.SpawnRadius),
            },
            rooms,
            doors,
            doors_all_open = AllDoorsOpen(ship),
        });
    }

    /// <summary>Diagnostics: the map's solid colliders per layer, and which layers the player's collision matrix ignores.</summary>
    private static object LayerStats(ShipStatus ship, PlayerControl pc)
    {
        var counts = new Dictionary<string, int>();
        foreach (var c in ship.GetComponentsInChildren<Collider2D>())
        {
            if (c == null || !c.enabled || c.isTrigger) continue;
            var n = LayerMask.LayerToName(c.gameObject.layer) + "#" + c.gameObject.layer;
            counts[n] = counts.TryGetValue(n, out var k) ? k + 1 : 1;
        }
        var ignored = new List<string>();
        for (int i = 0; i < 32; i++) if (Physics2D.GetIgnoreLayerCollision(pc.gameObject.layer, i)) ignored.Add(i.ToString());
        return new { player_layer = LayerMask.LayerToName(pc.gameObject.layer) + "#" + pc.gameObject.layer, solid_by_layer = counts, player_ignores = ignored };
    }

    /// <summary>Diagnostics: all the player's colliders (the physical body the game uses against walls).</summary>
    private static List<object> BodyColliders(PlayerControl pc)
    {
        var list = new List<object>();
        foreach (var c in pc.GetComponentsInChildren<Collider2D>(true))
        {
            if (c == null) continue;
            var circ = c.TryCast<CircleCollider2D>(); var box = c.TryCast<BoxCollider2D>(); var cap = c.TryCast<CapsuleCollider2D>();
            list.Add(new
            {
                name = c.gameObject == pc.gameObject ? "(player transform)" : c.gameObject.name,   // the player object is named after the account's player name: never write it
                kind = Try(() => c.GetIl2CppType().Name), enabled = c.enabled, trigger = c.isTrigger,
                layer = LayerMask.LayerToName(c.gameObject.layer),
                radius = circ != null ? (float?)circ.radius : null,
                size = box != null ? new[] { box.size.x, box.size.y } : cap != null ? new[] { cap.size.x, cap.size.y } : null,
                offset = new[] { c.offset.x, c.offset.y },
                world_center = new[] { c.bounds.center.x, c.bounds.center.y }, world_extents = new[] { c.bounds.extents.x, c.bounds.extents.y },
                scale = new[] { c.transform.lossyScale.x, c.transform.lossyScale.y },
            });
        }
        list.Add(new { name = "(player transform)", pos = new[] { pc.transform.position.x, pc.transform.position.y }, true_pos = new[] { pc.GetTruePosition().x, pc.GetTruePosition().y } });
        return list;
    }

    private static bool AllDoorsOpen(ShipStatus ship)
    {
        try { foreach (var d in ship.AllDoors) if (!d.IsOpen) return false; } catch { }
        return true;
    }

    private static Bounds Merge(Bounds a, Bounds b) { a.Encapsulate(b); return a; }

    /// <summary>Rows [row0, row1) of the grid: 1 = walkable. Origin (x0, y0), `nx` columns, cell side `res` (world). Packed bits, least significant first.</summary>
    internal static string Rows(JsonElement msg)
    {
        var pc = Me();
        var body = pc != null ? Body(pc) : null;
        if (pc == null || body == null) return JsonSerializer.Serialize(new { type = "map_rows", error = "no local player" });
        float x0 = msg.GetProperty("x0").GetSingle(), y0 = msg.GetProperty("y0").GetSingle(), res = msg.GetProperty("res").GetSingle();
        int nx = msg.GetProperty("nx").GetInt32(), row0 = msg.GetProperty("row0").GetInt32(), row1 = msg.GetProperty("row1").GetInt32();
        // Layers that block the player: by name (default Ship + ShortObjects); Unity's collision matrix is no use (the game reports everything as ignored).
        int mask;
        if (msg.TryGetProperty("layers", out var ls) && ls.ValueKind == JsonValueKind.Array)
        {
            var names = new List<string>();
            foreach (var n in ls.EnumerateArray()) { var v = n.GetString(); if (!string.IsNullOrEmpty(v)) names.Add(v); }
            mask = LayerMask.GetMask(names.ToArray());
        }
        else mask = msg.TryGetProperty("mask", out var mk) ? mk.GetInt32() : LayerMask.GetMask("Ship", "ShortObjects");
        var (circle, half, off) = body.Value;
        var pad = msg.TryGetProperty("pad", out var pd) ? pd.GetSingle() : 0f;   // extra margin on the body (conservative near corners)
        half += new Vector2(pad, pad);
        // "walls" mode: line-of-sight points. No body and no offset: a circle that covers the whole cell marks the cells a wall line crosses.
        if (msg.TryGetProperty("wall", out var wl) && wl.GetBoolean()) { circle = true; off = Vector2.zero; half = new Vector2(res * 0.71f, res * 0.71f); }
        var bytesPerRow = (nx + 7) / 8;
        var buf = new byte[(row1 - row0) * bytesPerRow];
        var old = Physics2D.queriesHitTriggers;
        Physics2D.queriesHitTriggers = false;
        try
        {
            for (int r = row0; r < row1; r++)
                for (int i = 0; i < nx; i++)
                {
                    // The cell is a STATE position; the body collider's centre sits `off` above/beside it.
                    var center = new Vector2(x0 + (i + 0.5f) * res, y0 + (r + 0.5f) * res) + off;
                    var hit = circle ? Physics2D.OverlapCircle(center, half.x, mask) : Physics2D.OverlapBox(center, half * 2f, 0f, mask);
                    if (hit == null) buf[(r - row0) * bytesPerRow + i / 8] |= (byte)(1 << (i % 8));
                }
        }
        finally { Physics2D.queriesHitTriggers = old; }
        return JsonSerializer.Serialize(new { type = "map_rows", row0, row1, nx, mask, bits = Convert.ToBase64String(buf) });
    }

    /// <summary>Diagnostics: all colliders (any layer, including triggers) near a point.</summary>
    internal static string Probe(JsonElement msg)
    {
        float x = msg.GetProperty("x").GetSingle(), y = msg.GetProperty("y").GetSingle();
        float r = msg.TryGetProperty("r", out var rr) ? rr.GetSingle() : 0.25f;
        var found = new List<object>();
        foreach (var c in Physics2D.OverlapCircleAll(new Vector2(x, y), r))
        {
            if (c == null) continue;
            string path = c.gameObject.name;
            try { var t = c.transform.parent; int k = 0; while (t != null && k++ < 3) { path = t.name + "/" + path; t = t.parent; } } catch { }
            found.Add(new
            {
                name = path,
                layer = LayerMask.LayerToName(c.gameObject.layer) + "#" + c.gameObject.layer,
                trigger = c.isTrigger,
                kind = Try(() => c.GetIl2CppType().Name),
                enabled = c.enabled,
                bounds = Rect(c),
            });
        }
        return JsonSerializer.Serialize(new { type = "map_probe", x, y, r, found });
    }

    /// <summary>Diagnostics (read-only): summary of the scene's colliders per layer, the large colliders (outer limits) and what the local player's body collides with right now
    /// (it serves to map where a GHOST walks: it goes through walls and furniture, but there is an outer limit).</summary>
    internal static string Colliders()
    {
        var all = UnityEngine.Object.FindObjectsOfType<Collider2D>();
        var layers = new Dictionary<string, (int n, int enabled, int trigger)>();
        var big = new List<object>();
        foreach (var c in all)
        {
            if (c == null) continue;
            var name = LayerMask.LayerToName(c.gameObject.layer) + "#" + c.gameObject.layer;
            layers.TryGetValue(name, out var s);
            layers[name] = (s.n + 1, s.enabled + (c.enabled ? 1 : 0), s.trigger + (c.isTrigger ? 1 : 0));
            var b = c.bounds;
            if (Math.Max(b.size.x, b.size.y) > 15f)
            {
                string path = c.gameObject.name;
                try { var t = c.transform.parent; int k = 0; while (t != null && k++ < 3) { path = t.name + "/" + path; t = t.parent; } } catch { }
                big.Add(new { name = path, layer = name, kind = Try(() => c.GetIl2CppType().Name), enabled = c.enabled, trigger = c.isTrigger, bounds = Rect(c), outline = Outline(c) });
            }
        }
        var me = Me();
        object? mine = null;
        if (me != null)
        {
            int layer = me.gameObject.layer;
            var collides = new List<string>();
            for (int i = 0; i < 32; i++) if (!Physics2D.GetIgnoreLayerCollision(layer, i)) { var n = LayerMask.LayerToName(i); if (!string.IsNullOrEmpty(n)) collides.Add(n + "#" + i); }
            var cols = new List<object>();
            foreach (var c in me.GetComponentsInChildren<Collider2D>(true)) cols.Add(new { kind = Try(() => c.GetIl2CppType().Name), enabled = c.enabled, trigger = c.isTrigger, layer = LayerMask.LayerToName(c.gameObject.layer), bounds = Rect(c) });
            mine = new { layer = LayerMask.LayerToName(layer) + "#" + layer, dead = Try(() => me.Data.IsDead), can_move = me.CanMove, pos = new[] { me.GetTruePosition().x, me.GetTruePosition().y }, collides_with = collides, colliders = cols };
        }
        var summary = new List<object>();
        foreach (var kv in layers) summary.Add(new { layer = kv.Key, count = kv.Value.n, enabled = kv.Value.enabled, triggers = kv.Value.trigger });
        return JsonSerializer.Serialize(new { type = "map_colliders", layers = summary, big, me = mine });
    }

    /// <summary>Diagnostics (read-only): for each pair of points [x1, y1, x2, y2], the GAME's own line-of-sight test against the shadow layer (`Constants.ShadowMask`):
    /// `true` = something blocks the light between the two points. It serves to validate the shadow grid Python uses for the field of view.</summary>
    internal static string Los(JsonElement msg)
    {
        var res = new List<bool>();
        foreach (var q in msg.GetProperty("pairs").EnumerateArray())
        {
            var a = new Vector2(q[0].GetSingle(), q[1].GetSingle());
            var b = new Vector2(q[2].GetSingle(), q[3].GetSingle());
            res.Add(PhysicsHelpers.AnythingBetween(a, b, Constants.ShadowMask, false));
        }
        return JsonSerializer.Serialize(new { type = "map_los", blocked = res });
    }

    internal static string Handle(JsonElement msg)
    {
        var what = msg.TryGetProperty("what", out var w) ? w.GetString() : "meta";
        try { return what == "rows" ? Rows(msg) : what == "probe" ? Probe(msg) : what == "colliders" ? Colliders() : what == "los" ? Los(msg) : Meta(); }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[geo] error: {e.Message}"); return JsonSerializer.Serialize(new { type = "map_geometry", error = e.Message }); }
    }
}
