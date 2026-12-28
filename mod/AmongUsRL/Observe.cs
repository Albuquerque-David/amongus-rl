// Parts of the environment's observation (`amongus_v1`). READ-ONLY: the mod does not change the game, it only reports what the game shows the local player.
//   - `SpiritFeed`: the Spirit Guide ("Influencer") message the game delivered to the local player (the images shown in the HUD popup).
//   - `FrameGrab`: the game's screen downscaled (`frame` operation), what a human sees.
// Checked in the real game by the lab tests (frame capture and the message hook).
using System;
using System.Collections.Generic;
using System.Text.Json;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

/// <summary>Spirit Guide ("Influencer") messages each player sees. Local player: what the game's HUD feed is showing now (up to 3 messages, each with up to 3 images).
/// Dummy players: the game discards messages addressed to them (`ClientId: -1`, there is no client), so the mod stores them on sending and replays the queue (minimum interval between messages) and the message
/// lifetime of the game. Measured in the game: 56 images, 3 per message, lifetime 5 s, minimum interval 3 s, up to 3 visible messages.</summary>
internal static class SpiritFeed
{
    private sealed class Msg { public int Id; public int[] Images = Array.Empty<int>(); public float ActiveAt; }

    private static readonly Dictionary<byte, List<Msg>> Inbox = new();
    private static readonly Dictionary<byte, float> LastActive = new();
    private static int _nextId = 1;
    private static SocialMediumFeedSystem? _feed;
    private static float _nextSearch;

    /// <summary>Sends seen by the hook (diagnostics): bytes, the game's network destination and whether the destination is a dummy.</summary>
    internal static readonly List<object> Sends = new();
    internal static byte LastTarget = 255;
    internal static int LastSender = -1;
    internal static bool LastTargetDummy;

    internal static void Reset() { Inbox.Clear(); LastActive.Clear(); Sends.Clear(); _feed = null; }

    private static SocialMediumFeedSystem? Feed()
    {
        if (_feed != null) return _feed;
        if (Time.unscaledTime < _nextSearch) return null;
        _nextSearch = Time.unscaledTime + 2f; // does not search at every step if the map has no feed
        _feed = UnityEngine.Object.FindObjectOfType<SocialMediumFeedSystem>();
        return _feed;
    }

    /// <summary>Game hook (`AddImageToFeed`, already on the receiving client): only remembers the feed and logs.</summary>
    internal static void OnReceived(SocialMediumFeedSystem feed, Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte> ids)
    {
        _feed = feed;
        try
        {
            var list = new List<int>();
            if (ids != null) foreach (var b in ids) list.Add(b);
            Plugin.Instance.Log.LogInfo($"[spirit] received by the local player: images [{string.Join(",", list)}]");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[spirit] could not read the message: {e.Message}"); }
    }

    /// <summary>Message sent to a dummy (the game would discard it): goes into its inbox, after the minimum interval since the previous message (the game's feed queue).</summary>
    internal static void OnSentToDummy(byte target, List<int> images)
    {
        if (images.Count == 0) return;
        var min = SocialMediumFeedSystem.MIN_SECONDS_BEFORE_IMAGE_SWITCH;
        LastActive.TryGetValue(target, out var last);
        if (!LastActive.ContainsKey(target)) last = float.NegativeInfinity;
        var at = Math.Max(Time.time, last + min);
        LastActive[target] = at;
        if (!Inbox.TryGetValue(target, out var l)) Inbox[target] = l = new List<Msg>();
        l.Add(new Msg { Id = _nextId++, Images = images.ToArray(), ActiveAt = at });
        if (l.Count > 8) l.RemoveAt(0);
    }

    /// <summary>Delivers a ghost's message to `target` (used when the send does not go through the game's panel: semantic choice). Local destination: the game's feed; dummy: its inbox
    /// (the game would discard it). Destination with a network client (another human): not supported yet.</summary>
    internal static void Deliver(PlayerControl sender, PlayerControl target, List<int> images)
    {
        var local = PlayerControl.LocalPlayer;
        if (local != null && target.PlayerId == local.PlayerId)
        {
            var bytes = new byte[images.Count];
            for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)images[i];
            Feed()?.AddImageToFeed(new Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte>(bytes));
        }
        else if (target.isDummy) OnSentToDummy(target.PlayerId, images);
        else { Acts.WarnOnce("spirit-client", "Spirit Guide message to a player with a network client: use the game's panel"); return; }
        RewardFacts.OnSpiritSent(sender.PlayerId, target.PlayerId);
        var rec = new { images, from_semantic = true, target = (int)target.PlayerId };
        Sends.Add(rec);
        Plugin.Instance.Log.LogInfo($"[spirit] semantic send from player_{sender.PlayerId} to player_{target.PlayerId}: [{string.Join(",", images)}]");
    }

    /// <summary>The player's `spirit_msg` field (up to 3 visible messages, newest first), or null. `recent` goes from 1 (just appeared) to 0 (gone).</summary>
    internal static object? For(PlayerControl pc)
    {
        var msgs = new List<object>();
        float life = SocialMediumFeedSystem.MESSAGE_LIFETIME_SECONDS;
        int pool = 0;
        var local = PlayerControl.LocalPlayer;
        if (local != null && pc.PlayerId == local.PlayerId)
        {
            var feed = Feed();
            if (feed == null || feed.activeMessages == null) return null;
            var sprites = ShipStatus.Instance != null ? ShipStatus.Instance.GetSocialMediumSpriteList() : null;
            pool = sprites != null ? sprites.Count : 0;
            foreach (var m in feed.activeMessages) // from oldest to newest; the expired ones stay in the list without visible images
            {
                if (m == null) continue;
                var imgs = new List<int>();
                foreach (var i in SpiritLabInfo.ImagesOf(m, sprites)) if (i >= 0) imgs.Add(i);
                float a = 0f;
                foreach (var x in SpiritLabInfo.AlphaOf(m)) a = Math.Max(a, x);
                if (imgs.Count == 0 || a <= 0.02f) continue;
                msgs.Add(new { id = (long)m.Pointer, images = imgs, recent = Math.Min(1f, a / 0.8f) }); // the transparency is what shows on screen (0.8 at the peak)
            }
        }
        else if (Inbox.TryGetValue(pc.PlayerId, out var list))
        {
            var now = Time.time;
            foreach (var m in list)
            {
                var age = now - m.ActiveAt;
                if (age < 0 || age > life) continue; // still in the queue, or already gone
                msgs.Add(new { id = (long)m.Id, images = m.Images, recent = 1f - age / life });
            }
            pool = ShipStatus.Instance != null && ShipStatus.Instance.GetSocialMediumSpriteList() != null ? ShipStatus.Instance.GetSocialMediumSpriteList().Count : 0;
        }
        if (msgs.Count == 0) return null;
        msgs.Reverse();
        if (msgs.Count > 3) msgs.RemoveRange(3, msgs.Count - 3);
        return new { messages = msgs, pool, lifetime = life };
    }
}

/// <summary>Reading of the images the game shows in a received message (index in the image set and transparency).</summary>
internal static class SpiritLabInfo
{
    internal static List<float> AlphaOf(SpiritGuideReceivedMessage m)
    {
        var l = new List<float>();
        try { if (m.receivedImages != null) foreach (var ri in m.receivedImages) l.Add(ri?.image != null ? ri.image.color.a : -1f); } catch { }
        return l;
    }

    /// <summary>Index of each image position of the message in the game's set (-1 = empty position).</summary>
    internal static List<int> ImagesOf(SpiritGuideReceivedMessage m, Il2CppSystem.Collections.Generic.List<Sprite>? pool)
    {
        var l = new List<int>();
        try
        {
            if (m.receivedImages == null) return l;
            foreach (var ri in m.receivedImages)
            {
                var sp = ri?.image?.sprite;
                if (sp == null || ri == null || !ri.image.enabled || ri.image.color.a <= 0.01f) continue;
                l.Add(pool != null ? pool.IndexOf(sp) : -1);
            }
        }
        catch { }
        return l;
    }
}

/// <summary>LAB SHORTCUT (tests only): delivers a Spirit Guide message to the local player through the game's own reception path
/// (`AddImageToFeed`: the popup shows in the HUD and the hook below records it). It serves to test the observation without a second game client. Without `images`, it only reports the image set.</summary>
internal static class SpiritLab
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    internal static object Handle(JsonElement msg)
    {
        var pool = ShipStatus.Instance != null ? ShipStatus.Instance.GetSocialMediumSpriteList() : null;
        var feed = UnityEngine.Object.FindObjectOfType<SocialMediumFeedSystem>();
        var ids = new List<byte>();
        if (msg.TryGetProperty("images", out var arr) && arr.ValueKind == JsonValueKind.Array) foreach (var e in arr.EnumerateArray()) ids.Add((byte)e.GetInt32());
        bool sent = false;
        if (ids.Count > 0 && feed != null)
        {
            feed.AddImageToFeed(new Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte>(ids.ToArray()));
            sent = true;
        }
        // Game feed diagnostics (read-only): how many images fit in a message, how many messages show at once, queue and minimum interval.
        var slots = Try(() => feed?.spiritGuideMessagePrefab?.GetComponent<SpiritGuideReceivedMessage>()?.receivedImages?.Count) ?? -1;
        var active = new List<object>();
        if (feed != null && feed.activeMessages != null)
            foreach (var m in feed.activeMessages)
                active.Add(new { elapsed = Try(() => m.TimeElapsedSeconds), running = Try(() => m.isRunning), images = SpiritLabInfo.ImagesOf(m, pool), alpha = SpiritLabInfo.AlphaOf(m) });
        return new
        {
            type = "spirit_lab", pool = pool != null ? pool.Count : -1, feed_found = feed != null, sent, lifetime = SocialMediumFeedSystem.MESSAGE_LIFETIME_SECONDS,
            min_seconds_between_images = SocialMediumFeedSystem.MIN_SECONDS_BEFORE_IMAGE_SWITCH, image_slots_per_message = slots,
            active_count = active.Count, queued = Try(() => feed?.messageFeed?.Count) ?? -1, seconds_since_last = Try(() => feed?.secondsSinceLastImage) ?? -1f,
            active, sends = SpiritFeed.Sends,
        };
    }
}

/// <summary>Diagnostics (read-only): keeps the message's target at the moment the ghost sends it and logs the send (bytes and network destination).</summary>
[HarmonyPatch(typeof(SpiritGuideRole), nameof(SpiritGuideRole.SendMessageToSelectedPlayer))]
internal static class SpiritSendTargetPatch
{
    public static void Prefix(SpiritGuideRole __instance)
    {
        try
        {
            var t = __instance.currentTarget;
            SpiritFeed.LastTarget = t != null ? t.PlayerId : (byte)255;
            SpiritFeed.LastSender = __instance.Player != null ? __instance.Player.PlayerId : -1;
            SpiritFeed.LastTargetDummy = t != null && t.isDummy;
        }
        catch { }
    }
}

[HarmonyPatch(typeof(ShipStatus), nameof(ShipStatus.SendSpiritGuideMessage))]
internal static class SpiritSendPatch
{
    public static void Prefix(object[] __args)
    {
        try
        {
            var bytes = new List<int>();
            if (__args[0] is Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte> arr) foreach (var b in arr) bytes.Add(b);
            var rec = new { images = bytes, client_id = __args[1]?.ToString(), local_client = AmongUsClient.Instance != null ? AmongUsClient.Instance.ClientId.ToString() : null, target = SpiritFeed.LastTarget, target_is_dummy = SpiritFeed.LastTargetDummy };
            SpiritFeed.Sends.Add(rec);
            if (bytes.Count > 0 && SpiritFeed.LastTarget != 255) RewardFacts.OnSpiritSent(SpiritFeed.LastSender, SpiritFeed.LastTarget); // the game's panel (mouse): who sent it to whom
            if (SpiritFeed.LastTargetDummy && SpiritFeed.LastTarget != 255) SpiritFeed.OnSentToDummy(SpiritFeed.LastTarget, bytes); // the game would discard it (ClientId -1): the mod delivers it to the dummy
            Plugin.Instance.Log.LogInfo($"[spirit] sent: {JsonSerializer.Serialize(rec)}");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[spirit] send hook: {e.Message}"); }
    }
}

/// <summary>`HandleSpiritGuideMessage` receives the message over the network and sends it to the HUD feed; the hook is on the feed, after the game has shown it.</summary>
[HarmonyPatch(typeof(SocialMediumFeedSystem), nameof(SocialMediumFeedSystem.AddImageToFeed))]
internal static class SpiritFeedPatch
{
    public static void Postfix(SocialMediumFeedSystem __instance, Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte> __0) => SpiritFeed.OnReceived(__instance, __0);
}

/// <summary>The game's screen downscaled to `width` x `height` (8-bit RGB, row 0 = top, in base64). Renders the screen's cameras, in depth order, into a small texture
/// (the same method as ML-Agents' `CameraSensor`), on the current frame and without waiting for the end of the frame. Use the game window's aspect ratio (e.g. 16:9), otherwise the framing changes.</summary>
internal static class FrameGrab
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    private static RenderTexture? _rt;
    private static Texture2D? _tex;
    private static int _w, _h;

    internal static object Handle(JsonElement msg)
    {
        int w = msg.TryGetProperty("width", out var jw) ? jw.GetInt32() : 128;
        int h = msg.TryGetProperty("height", out var jh) ? jh.GetInt32() : 72;
        if (w < 8 || h < 8 || w > 1920 || h > 1080) return new { type = "frame", error = $"invalid size {w}x{h} (8..1920 x 8..1080)" };
        if (_rt == null || _tex == null || w != _w || h != _h)
        {
            if (_rt != null) { _rt.Release(); UnityEngine.Object.Destroy(_rt); }
            if (_tex != null) UnityEngine.Object.Destroy(_tex);
            _rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32);
            _tex = new Texture2D(w, h, TextureFormat.RGB24, false);
            _w = w; _h = h;
        }
        var cams = new List<Camera>();
        foreach (var c in Camera.allCameras) if (c != null && c.enabled && c.targetTexture == null) cams.Add(c); // only the cameras that draw to the screen
        cams.Sort((a, b) => a.depth.CompareTo(b.depth));
        var windowAspect = Screen.height > 0 ? (float)Screen.width / Screen.height : 0f;
        // The light and shadow mask (lights out, the walls that hide what is behind them) is drawn by the `ShadowCamera` into a texture of its own, which the main camera then reads. In a window Unity
        // renders it every frame; in the windowless `-batchmode` mode it never does, and the screen would come out fully lit (the agent would see more than a person does). Rendering the cameras that
        // draw to a texture first brings the mask up to date (and costs nothing worth speaking of when it already is).
        var maskCams = new List<Camera>();
        foreach (var c in Camera.allCameras) if (c != null && c.enabled && c.targetTexture != null && c.targetTexture != _rt) maskCams.Add(c);
        maskCams.Sort((a, b) => a.depth.CompareTo(b.depth));
        foreach (var c in maskCams) { try { c.Render(); } catch { } }
        foreach (var c in cams)
        {
            try { c.targetTexture = _rt; c.Render(); }
            finally { c.targetTexture = null; }
        }
        var prev = RenderTexture.active;
        try
        {
            RenderTexture.active = _rt;
            _tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            _tex.Apply(false);
        }
        finally { RenderTexture.active = prev; }
        var data = _tex.GetRawTextureData();
        var raw = data.AsSpan(); // RGB24 with no padding; copied by rows: reading pixel by pixel crosses into the game each time (0.3 s for 1280x720)
        var rgb = new byte[w * h * 3];
        for (int y = 0; y < h; y++) raw.Slice((h - 1 - y) * w * 3, w * 3).CopyTo(rgb.AsSpan(y * w * 3)); // the texture starts at the bottom; the environment's image starts at the top
        GC.KeepAlive(data);   // a span does not keep the game's array alive: collected halfway through, the copy would read freed memory
        return new
        {
            type = "frame", width = w, height = h, format = "rgb8", cameras = cams.Count, window = new { w = Screen.width, h = Screen.height },
            ortho = Try(() => Camera.main != null ? (float?)Camera.main.orthographicSize : null), // half the view height, in game units (to convert pixels to world)
            aspect_ok = windowAspect <= 0 || Math.Abs(windowAspect - (float)w / h) < 0.02f,
            all_cameras = Try(() =>
            {
                var l = new List<object>();
                foreach (var c in Camera.allCameras) if (c != null) l.Add(new { name = c.name, enabled = c.enabled, depth = c.depth, target = c.targetTexture != null ? $"{c.targetTexture.width}x{c.targetTexture.height}" : null, mask = c.cullingMask, ortho = c.orthographic });
                return l;
            }), // diagnostics: every camera, to see which ones draw the light/shadow mask
            rgb = Convert.ToBase64String(rgb),
        };
    }
}
