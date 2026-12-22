// Minigame "oracle": READ-ONLY access to the internal state of the open minigame (wire colours, reactor sequence, lever target...).
//
// It serves to write, in Python, scripted experts that solve each task WITH MOUSE ACTIONS ONLY (a development tool, not published): they validate that the
// virtual mouse can complete the task and provide demonstrations. It is NOT part of the agent's action space, which only sees and clicks through the interface
// (and the final, real player does not use this module). A failed read returns null.
using System;
using System.Collections.Generic;
using UnityEngine;

namespace AmongUsRL;

internal static class Oracle
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    /// <summary>Local position of the minigame on the screen (normalised).</summary>
    private static object? LocalToScreen(Component basis, Vector2 local)
    {
        var cam = UiInfo.CameraFor(basis.gameObject);
        if (cam == null) return null;
        var p = cam.WorldToScreenPoint(basis.transform.TransformPoint(local));
        return new { x = p.x / Screen.width, y = 1f - p.y / Screen.height };
    }

    private static UiRect? R(Component? c) => c == null ? null : UiInfo.Rect(c);
    private static UiRect? R(GameObject? g) => g == null ? null : UiInfo.Rect(g);

    /// <summary>Internal state of the local player's role that the interface does not show as text (test oracle; read-only). Today: the Spirit Guide ("Influencer").</summary>
    internal static object? LocalRoleState()
    {
        var role = Try(() => PlayerControl.LocalPlayer.Data.Role);
        var sg = role == null ? null : Try(() => role.TryCast<SpiritGuideRole>());
        if (sg == null) return null;
        return new
        {
            spirit_guide = new
            {
                cooling_down = Try(() => sg.IsCoolingDown),
                sending_image = Try(() => sg.SendingImage),
                panel_open = Minigame.Instance != null && Try(() => Minigame.Instance.TryCast<SpiritGuidePanelMinigame>() != null),
                selected_images = Try(() => sg.selectedImageButtons.Count),
                panel_images = Try(() => sg.imageButtons.Count),
                current_target = Try(() => sg.currentTarget != null ? (int)sg.currentTarget.PlayerId : -1),
            },
        };
    }

    internal static object? ForOpenMinigame()
    {
        var mg = Minigame.Instance;
        if (mg == null) return null;
        try
        {
            var task = Try(() => mg.MyNormTask);
            var taskData = new List<int>();
            try { if (task != null && task.Data != null) foreach (var b in task.Data) taskData.Add(b); } catch { }
            var common = new { step = Try(() => task?.taskStep), max_step = Try(() => task?.MaxStep), task_type = Try(() => task?.TaskType.ToString()), data = taskData };
            object? data = null;
            string t = mg.GetIl2CppType().Name;
            switch (t)
            {
                case "WireMinigame": data = Wires(mg); break;
                case "ShieldMinigame": data = Shields(mg); break;
                case "SimonSaysGame": data = Simon(mg); break;
                case "SampleMinigame": data = Sample(mg); break;
                case "SweepMinigame": data = Sweep(mg); break;
                case "AlignGame": data = Align(mg); break;
                case "CourseMinigame": data = Course(mg); break;
                case "NavigationMinigame": data = Nav(mg); break;
                case "LeafMinigame": data = Leaves(mg); break;
                case "DivertPowerMinigame": data = Divert(mg); break;
                case "UnlockManifoldsMinigame": data = Manifolds(mg); break;
                case "MultistageMinigame": data = Multi(mg); break;
                case "MedScanMinigame": data = Scan(mg); break;
                case "WeaponsMinigame": data = Weapons(mg); break;
                case "VentCleaningMinigame": data = Vent(mg); break;
            }
            var result = new { type = t, common, data };
            try { System.Text.Json.JsonSerializer.Serialize(result); } // data that cannot be serialised must not bring down the whole ui_dump
            catch (Exception e) { return new { type = t, error = "oracle not serialisable: " + e.Message }; }
            return result;
        }
        catch (Exception e) { return new { error = e.Message }; }
    }

    private static object? Wires(Minigame mg)
    {
        var w = mg.TryCast<WireMinigame>();
        if (w == null) return null;
        var left = new List<object?>(); var right = new List<object?>(); var expected = new List<int>(); var actual = new List<int>();
        for (int i = 0; i < w.LeftNodes.Length; i++) left.Add(R(w.LeftNodes[i]));
        for (int i = 0; i < w.RightNodes.Length; i++) right.Add(R(w.RightNodes[i]));
        for (int i = 0; i < w.ExpectedWires.Length; i++) expected.Add(w.ExpectedWires[i]);
        for (int i = 0; i < w.ActualWires.Length; i++) actual.Add(w.ActualWires[i]);
        return new { left, right, expected, actual };
    }

    private static object? Shields(Minigame mg)
    {
        var s = mg.TryCast<ShieldMinigame>();
        if (s == null) return null;
        var cells = new List<object>();
        for (int i = 0; i < s.Shields.Length; i++)
        {
            var c = s.Shields[i].color;
            cells.Add(new { rect = R(s.Shields[i]), on = Mathf.Approximately(c.r, s.OnColor.r) && Mathf.Approximately(c.g, s.OnColor.g) && Mathf.Approximately(c.b, s.OnColor.b),
                            color = new[] { c.r, c.g, c.b } });
        }
        return new { cells, on_color = new[] { s.OnColor.r, s.OnColor.g, s.OnColor.b }, off_color = new[] { s.OffColor.r, s.OffColor.g, s.OffColor.b } };
    }

    private static object? Simon(Minigame mg)
    {
        var g = mg.TryCast<SimonSaysGame>();
        if (g == null) return null;
        var ops = new List<int>(); var buttons = new List<object?>(); var lit = new List<bool>();
        foreach (var o in g.operations) ops.Add(o);
        for (int i = 0; i < g.Buttons.Length; i++) { buttons.Add(R(g.Buttons[i])); int k = i; lit.Add(Try(() => { var c = g.Buttons[k].GetComponent<SpriteRenderer>().color; return Mathf.Abs(c.r - g.gray.r) + Mathf.Abs(c.g - g.gray.g) + Mathf.Abs(c.b - g.gray.b) > 0.05f; })); }
        var colors = new List<float[]>();
        for (int i = 0; i < g.Buttons.Length; i++) { int k = i; colors.Add(Try(() => { var c = g.Buttons[k].GetComponent<SpriteRenderer>().color; return new[] { c.r, c.g, c.b }; }) ?? new float[0]); }
        var sprites = new List<string?>();
        for (int i = 0; i < g.Buttons.Length; i++) { int k = i; sprites.Add(Try(() => g.Buttons[k].GetComponent<SpriteRenderer>().sprite.name)); }
        var left = new List<float[]>(); var leftOn = new List<bool>(); var leftRects = new List<object?>();
        try
        {
            for (int i = 0; i < g.LeftSide.Length; i++)
            {
                int k = i;
                left.Add(Try(() => { var c = g.LeftSide[k].color; return new[] { c.r, c.g, c.b, c.a }; }) ?? new float[0]);
                leftOn.Add(Try(() => g.LeftSide[k].gameObject.activeInHierarchy && g.LeftSide[k].color.a > 0.5f));
                leftRects.Add(R(g.LeftSide[k]));
            }
        }
        catch { }
        return new { ops, buttons, lit, colors, sprites, left, left_on = leftOn, left_rects = leftRects, gray = new[] { g.gray.r, g.gray.g, g.gray.b }, index_count = Try(() => g.IndexCount), flash_time = g.flashTime, user_flash = g.userButtonFlashTime };
    }

    private static object? Sample(Minigame mg)
    {
        var s = mg.TryCast<SampleMinigame>();
        if (s == null) return null;
        var buttons = new List<object?>(); var lower = new List<object?>(); var tubes = new List<object>();
        for (int i = 0; i < s.Buttons.Length; i++) buttons.Add(R(s.Buttons[i]));
        for (int i = 0; i < s.LowerButtons.Length; i++) lower.Add(R(s.LowerButtons[i]));
        return new { state = s.State.ToString(), anomaly = s.AnomalyId, buttons, lower, upper = Try(() => s.UpperText.text), lower_text = Try(() => s.LowerText.text) };
    }

    private static object? Sweep(Minigame mg)
    {
        var s = mg.TryCast<SweepMinigame>();
        if (s == null) return null;
        var spinners = new List<float>(); var shadows = new List<float>();
        for (int i = 0; i < s.Spinners.Length; i++) spinners.Add(s.Spinners[i].transform.eulerAngles.z);
        for (int i = 0; i < s.Shadows.Length; i++) shadows.Add(s.Shadows[i].transform.eulerAngles.z);
        return new { idx = s.spinnerIdx, spinners, shadows, timer = s.timer, rate = s.SpinRate };
    }

    private static object? Align(Minigame mg)
    {
        var a = mg.TryCast<AlignGame>();
        if (a == null) return null;
        return new { slider = R(a.col), centerline = R(a.centerline), engine = R(a.engine), y_range = new[] { a.YRange.min, a.YRange.max }, initial_y = a.initialY,
                     slider_y = a.col.transform.localPosition.y };
    }

    private static object? Course(Minigame mg)
    {
        var c = mg.TryCast<CourseMinigame>();
        if (c == null) return null;
        var path = new List<object?>();
        var cam = UiInfo.CameraFor(c.gameObject);
        for (int i = 0; i < c.PathPoints.Length && cam != null; i++)
        {
            var p = cam.WorldToScreenPoint(c.transform.TransformPoint(c.PathPoints[i]));
            path.Add(new { x = p.x / Screen.width, y = 1f - p.y / Screen.height, world = new[] { c.PathPoints[i].x, c.PathPoints[i].y } });
        }
        return new { ship = R(c.Ship), destination = R(c.Destination), path, num_points = c.NumPoints };
    }

    private static object? Nav(Minigame mg)
    {
        var n = mg.TryCast<NavigationMinigame>();
        if (n == null) return null;
        return new { crosshair_local = new[] { n.crossHair.x, n.crossHair.y }, crosshair = R(n.CrossHairImage), hitbox = R(n.hitbox) };
    }

    private static object? Leaves(Minigame mg)
    {
        var l = mg.TryCast<LeafMinigame>();
        if (l == null) return null;
        var leaves = new List<object?>();
        for (int i = 0; i < l.Leaves.Count; i++) leaves.Add(R(l.Leaves[i]));
        var arrows = new List<object?>();
        try { foreach (var a in l.Arrows) arrows.Add(R(a)); } catch { }
        return new { leaves, arrows, valid_min = LocalToScreen(l, l.ValidArea.min), valid_max = LocalToScreen(l, l.ValidArea.max) };
    }

    private static object? Divert(Minigame mg)
    {
        var d = mg.TryCast<DivertPowerMinigame>();
        if (d == null) return null;
        var sliders = new List<object?>(); var order = new List<string>();
        for (int i = 0; i < d.Sliders.Length; i++) sliders.Add(R(d.Sliders[i]));
        for (int i = 0; i < d.SliderOrder.Length; i++) order.Add(d.SliderOrder[i].ToString());
        var target = Try(() => mg.MyNormTask.TryCast<DivertPowerTask>().TargetSystem.ToString());
        return new { sliders, order, target, slider_y = new[] { d.SliderY.min, d.SliderY.max } };
    }

    private static object? Manifolds(Minigame mg)
    {
        var u = mg.TryCast<UnlockManifoldsMinigame>();
        if (u == null) return null;
        var buttons = new List<object>();
        for (int i = 0; i < u.Buttons.Length; i++)
        {
            string? text = Try(() => u.Buttons[i].GetComponentInChildren<TMPro.TMP_Text>().text);
            var names = new List<string>();
            try { foreach (var sr in u.Buttons[i].GetComponentsInChildren<SpriteRenderer>()) names.Add(sr.sprite != null ? sr.sprite.name : "?"); } catch { }
            var cols = new List<float[]>();
            try { foreach (var sr in u.Buttons[i].GetComponentsInChildren<SpriteRenderer>()) cols.Add(new[] { sr.color.r, sr.color.g, sr.color.b }); } catch { }
            var pb = u.Buttons[i].GetComponent<PassiveButton>();
            var events = new { click = Try(() => pb.OnClick.GetPersistentEventCount()), click_method = Try(() => pb.OnClick.GetPersistentMethodName(0)),
                               on_down = Try(() => pb.OnDown), on_up = Try(() => pb.OnUp), on_repeat = Try(() => pb.OnRepeat),
                               handle_down = Try(() => pb.HandleDown), handle_up = Try(() => pb.HandleUp), handle_repeat = Try(() => pb.HandleRepeat) };
            buttons.Add(new { rect = R(u.Buttons[i]), text, sprites = names, colors = cols, name = u.Buttons[i].gameObject.name, events });
        }
        return new { buttons, counter = u.buttonCounter, animating = u.animating };
    }

    private static object? Multi(Minigame mg)
    {
        var m = mg.TryCast<MultistageMinigame>();
        if (m == null) return null;
        var rs = Try(() => m.stage.TryCast<RefuelStage>());
        object? refuel = rs == null ? null : new { is_down = rs.isDown, timer = rs.timer, complete = rs.complete, duration = rs.RefuelDuration, using_controller = rs.usingController };
        return new { stage = Try(() => m.stage.ToString()), stages = m.Stages.Length, refuel };
    }

    private static object? Scan(Minigame mg)
    {
        var s = mg.TryCast<MedScanMinigame>();
        if (s == null) return null;
        return new { state = s.state.ToString(), timer = s.ScanTimer, duration = s.ScanDuration, walking = s.walking };
    }

    private static object? Weapons(Minigame mg)
    {
        var w = mg.TryCast<WeaponsMinigame>();
        if (w == null) return null;
        return new { timer = w.Timer, score = Try(() => w.ScoreText.text), reticle = R(w.TargetReticle) };
    }

    private static object? Vent(Minigame mg)
    {
        var v = mg.TryCast<VentCleaningMinigame>();
        if (v == null) return null;
        return new { dirts = v.numberOfDirts, cleaned = v.numberOfDirtsCleanedUp, threshold = v.cleaningDistanceThreshold, open = v.ventOpen };
    }
}
