// Virtual mouse: a pointer that the environment moves and clicks, without touching the real mouse.
//
// The game reads the pointer through the `Controller` class (the touch/mouse abstraction the interface and the minigames use): on every frame
// `Controller.Update()` fills `Touches[0]` (position, pressed button). After the original Update, this module overwrites that touch
// with the virtual pointer; for the game it is an ordinary mouse click (HUD buttons, minigames, voting, map).
// With no mouse action in this connection the pointer stays inactive and the real mouse works normally.
using System;
using System.Collections.Generic;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

internal static class VMouse
{
    /// <summary>Python sent some mouse action in this connection: the virtual pointer replaces the real mouse.</summary>
    internal static bool Active;
    internal static Vector2 Norm = new(0.5f, 0.5f);   // normalised position [0, 1], origin at the top-left corner of the screen
    /// <summary>The virtual pointer's button is pressed (for the demo drawing).</summary>
    internal static bool IsDown => _down || _held != null;
    private static bool _down;
    private static int _releaseAtFrame;
    private static float _releaseAtTime; // minimum REAL time of the click: without it, at a very high FPS (screen off, no vsync), 3 frames last milliseconds
    private static bool _loggedInject;

    /// <summary>A click is in progress: the step only ends afterwards, so the game sees "pressed" on distinct frames.</summary>
    internal static bool Busy => _releaseAtFrame != 0;

    internal static void Disable()
    {
        Active = false; _down = false; _releaseAtFrame = 0; _releaseAtTime = 0; _loggedInject = false; _hover = null; _held = null; Touch.Clear();
    }

    /// <summary>Interface that accepts clicks now (minigame, meeting, map or chat open, or the local player inside a vent: its arrows are clickable).</summary>
    internal static bool UiOpen()
    {
        var hud = Acts.Hud();
        return Minigame.Instance != null || MeetingHud.Instance != null || Acts.MapOpen() || (hud != null && hud.Chat != null && hud.Chat.IsOpenOrOpening) || InVent();
    }

    /// <summary>The local player is inside a vent (the game then shows arrows to the neighbouring vents, which are clicked with the mouse).</summary>
    internal static bool InVent()
    {
        try { var me = PlayerControl.LocalPlayer; return me != null && me.inVent && Vent.currentVent != null; }
        catch { return false; }
    }

    // A real mouse moves a little on EVERY frame. The environment sends one target per step; the pointer goes to it linearly during the step
    // (in game time), otherwise the minigame sees a one-shot jump and refuses the drag ("Too fast"). Press, release and click stay at the requested position.
    private static Vector2 _moveFrom, _moveTo;
    private static float _moveStart, _moveDur;

    internal static void Apply(string ev, float x, float y)
    {
        Active = true;
        var target = new Vector2(Mathf.Clamp01(x), Mathf.Clamp01(y));
        if (ev == "move")
        {
            _moveFrom = Norm; _moveTo = target; _moveStart = Time.time;
            _moveDur = Mathf.Max(Rt.FixedUpdates, 1) * Time.fixedDeltaTime;
        }
        else { Norm = target; _moveDur = 0; }
        // A click reaches the game through ONE path only: if there is an interface button (PassiveButton) under the pointer, it goes straight to it; otherwise it becomes a touch on the
        // Controller (big minigame buttons, drag, hold). Through both at once the game counts the click twice.
        switch (ev)
        {
            case "move": Hover(); break;
            case "press": if (UguiPress()) break; Press(); _down = _held == null; _releaseAtFrame = 0; break;
            case "release": if (UguiRelease()) break; _down = false; _releaseAtFrame = 0; Release(); break;
            case "click":
                if (UguiPress() && UguiRelease()) break;
                Press();
                if (_held == null) { _down = true; _releaseAtFrame = Time.frameCount + 3; _releaseAtTime = Time.unscaledTime + 0.07f; } // no button: touch on the Controller over >= 2 distinct frames
                Release();
                break;
        }
    }

    // ---- uGUI buttons (UnityEngine.UI.Button): the Spirit Guide panel's images ----
    // These buttons receive the click through Unity's EventSystem, which does not read the virtual pointer. The pointer's click on one of them calls the button's onClick,
    // the same one the EventSystem would call when releasing the mouse over it (press and release inside the same button). One path only: it does not become a touch on the Controller.
    private static SpiritGuideImageButton? _uHeld;

    private static SpiritGuideImageButton? UguiAt()
    {
        foreach (var img in UiInfo.SpiritImages())
        {
            var r = UiInfo.UguiRect(img);
            if (r != null && Mathf.Abs(Norm.x - r.x) <= r.w / 2f && Mathf.Abs(Norm.y - r.y) <= r.h / 2f) return img;
        }
        return null;
    }

    private static bool UguiPress() { _uHeld = UguiAt(); return _uHeld != null; }

    private static bool UguiRelease()
    {
        var held = _uHeld;
        _uHeld = null;
        if (held == null) return false;
        try
        {
            if (UguiAt() == held)
            {
                held.GetComponent<UnityEngine.UI.Button>().onClick.Invoke();
                Plugin.Instance.Log.LogInfo($"[mouse] click on uGUI button '{held.gameObject.name}'");
            }
        }
        catch (Exception e) { Acts.WarnOnce("vmouse-ugui", $"virtual mouse: uGUI click failed: {e.Message}"); }
        return true;
    }

    // ---- Interface buttons (PassiveButton) ----
    // The game's button manager does not read the Controller we inject (it reads the mouse through another path), so the click is delivered to the button
    // under the pointer through the same methods the manager would call: ReceiveMouseOver -> ReceiveClickDown -> ReceiveClickUp.
    private static PassiveButton? _hover, _held;
    private sealed class TouchMemo { public bool Down; public int StartFrame = -1, EndFrame = -1; }
    private static readonly Dictionary<IntPtr, TouchMemo> Touch = new();

    internal static PassiveButton? ButtonAt()
    {
        PassiveButton? best = null, bestBg = null;
        float bestZ = float.MaxValue, bestBgZ = float.MaxValue;
        var screen = ScreenPoint();
        var modal = Minigame.Instance != null ? Minigame.Instance.transform : null;
        var spirit = UiInfo.SpiritImages();
        foreach (var b in UnityEngine.Object.FindObjectsOfType<PassiveButton>())
        {
            if (b == null || !b.isActiveAndEnabled) continue;
            // An open minigame is modal: the HUD and the rest of the scene behind it receive no clicks (only the window and its "close on outside click" background).
            // Exception: the Spirit Guide panel's images sit in the world, outside the minigame's hierarchy, but they are its content.
            if (modal != null && !b.transform.IsChildOf(modal) && !UiInfo.IsUnder(b.transform, spirit)) continue;
            var col = b.GetComponent<Collider2D>();
            if (col == null || !col.enabled) continue;
            var cam = UiInfo.CameraFor(b.gameObject);
            if (cam == null || !col.OverlapPoint((Vector2)cam.ScreenToWorldPoint(screen))) continue;
            var z = b.transform.position.z;
            // Backgrounds that close the minigame on an outside click (BackgroundClose/OutsideClose) only count when NOTHING else is under the pointer.
            bool background = b.gameObject.name.Contains("BackgroundClose") || b.gameObject.name.Contains("OutsideClose");
            if (background) { if (z < bestBgZ) { bestBgZ = z; bestBg = b; } }
            else if (z < bestZ) { bestZ = z; best = b; } // the closest to the camera is on top
        }
        // Minigame elements that are NOT buttons (wires, sheets, big buttons that read the Controller) in front of the button or with no button: the click is theirs (touch on the Controller).
        float frontZ = FrontMinigameElementZ(screen);
        if (best != null) return frontZ < bestZ ? null : best;
        if (bestBg != null && frontZ < float.MaxValue) return null;
        return bestBg;
    }

    /// <summary>Lowest z (closest to the camera) among the open minigame's colliders that are neither buttons nor backgrounds and are under the pointer; float.MaxValue if there are none.</summary>
    private static float FrontMinigameElementZ(Vector3 screen)
    {
        float front = float.MaxValue;
        try
        {
            if (Minigame.Instance == null) return front;
            foreach (var col in Minigame.Instance.GetComponentsInChildren<Collider2D>())
            {
                if (col == null || !col.enabled || !col.gameObject.activeInHierarchy) continue;
                var n = col.gameObject.name;
                if (col.GetComponent<PassiveButton>() != null || n.Contains("Close") || n.Contains("Boundary")) continue;
                var cam = UiInfo.CameraFor(col.gameObject);
                if (cam != null && col.OverlapPoint((Vector2)cam.ScreenToWorldPoint(screen))) front = Mathf.Min(front, col.transform.position.z);
            }
        }
        catch { }
        return front;
    }

    private static void Hover()
    {
        var now = ButtonAt();
        if (now == _hover) return;
        try { _hover?.ReceiveMouseOut(); } catch { }
        try { now?.ReceiveMouseOver(); } catch { }
        _hover = now;
    }

    private static void Press()
    {
        Hover();
        _held = _hover;
        if (_held == null) return;
        try
        {
            // Like the game's button manager: the button only receives the event it declares it handles (HandleDown / HandleUp). Without this a button that acts on
            // release (e.g. the UnlockManifolds numbers) would be triggered twice per click (press and release) and the game would treat it as an error.
            if (_held.HandleDown) _held.ReceiveClickDown();
            Plugin.Instance.Log.LogInfo($"[mouse] pressed '{_held.gameObject.name}'");
        }
        catch (Exception e) { Acts.WarnOnce("vmouse-down", $"virtual mouse: ReceiveClickDown failed: {e.Message}"); }
    }

    private static void Release()
    {
        var held = _held;
        _held = null;
        if (held == null) return;
        try
        {
            if (ButtonAt() == held) { if (held.HandleUp) held.ReceiveClickUp(); Plugin.Instance.Log.LogInfo($"[mouse] released over '{held.gameObject.name}' (click)"); }
            else held.ReleaseButton(); // released outside the button: cancels the click, as with the real mouse
        }
        catch (Exception e) { Acts.WarnOnce("vmouse-up", $"virtual mouse: ReceiveClickUp failed: {e.Message}"); }
    }

    private static float _heldTime;
    private static int _heldTimeFrame = -1; // the frame whose time is already counted in _heldTime

    /// <summary>Called by the Ticker every frame and again before each injection into a Controller (<see cref="Inject"/>): repeats a held button,
    /// releases a click on the right frame and moves the pointer along its path.</summary>
    internal static void Tick()
    {
        // Holding a button: the game's button manager calls ReceiveRepeatDown every RepeatDuration while the mouse is pressed (e.g. filling the fuel).
        if (_held != null && _down)
        {
            try
            {
                if (_heldTimeFrame != Time.frameCount) { _heldTimeFrame = Time.frameCount; _heldTime += Time.deltaTime; } // once per frame, like the game's own repeat
                var every = Mathf.Max(_held.RepeatDuration, 0.02f);
                if (_heldTime >= every) { _heldTime = 0; _held.ReceiveRepeatDown(); }
            }
            catch { }
        }
        else _heldTime = 0;
        if (_releaseAtFrame != 0 && Time.frameCount >= _releaseAtFrame && Time.unscaledTime >= _releaseAtTime) { _down = false; _releaseAtFrame = 0; }
        if (_moveDur > 0)
        {
            var t = Mathf.Clamp01((Time.time - _moveStart) / _moveDur);
            Norm = Vector2.Lerp(_moveFrom, _moveTo, t);
            if (t >= 1f) _moveDur = 0;
        }
    }

    internal static int PbmInjects, OtherInjects;

    /// <summary>Camera whose world the controller uses: its own; the button manager (null mainCam) uses the interface camera, where the buttons are.</summary>
    internal static Camera? CameraOf(Controller c)
    {
        if (c.mainCam != null) return c.mainCam;
        try
        {
            if (DestroyableSingleton<PassiveButtonManager>.InstanceExists && DestroyableSingleton<PassiveButtonManager>.Instance.controller.Pointer == c.Pointer)
                return Acts.Hud() != null && Acts.Hud().UICamera != null ? Acts.Hud().UICamera : Camera.main;
        }
        catch { }
        return Camera.main;
    }

    internal static bool IsPbm(Controller c)
    {
        try { return DestroyableSingleton<PassiveButtonManager>.InstanceExists && DestroyableSingleton<PassiveButtonManager>.Instance.controller.Pointer == c.Pointer; }
        catch { return false; }
    }

    internal static Vector3 ScreenPoint() => new(Norm.x * Screen.width, (1f - Norm.y) * Screen.height, 0f);

    /// <summary>After the original Controller.Update: writes the virtual pointer into the main touch.</summary>
    internal static void Inject(Controller c)
    {
        Tick();
        var touches = c.Touches;
        if (touches == null || touches.Length == 0) return;
        var cam = CameraOf(c);
        if (cam == null) return;
        if (IsPbm(c)) PbmInjects++; else OtherInjects++;
        var t = touches[0];
        if (t == null) return;
        var screen = ScreenPoint();
        var world = (Vector2)cam.ScreenToWorldPoint(screen);
        // The touch state is ours (per controller): the game's WasDown does not keep what we write. The start and end of the touch are visible in ALL the
        // Update calls of the same frame (the game may call more than once; if only the first saw the TouchStart, the minigame would never start the drag).
        var st = Touch.TryGetValue(c.Pointer, out var known) ? known : new TouchMemo();
        if (Touch.Count > 64) Touch.Clear();
        if (st.Down != _down)
        {
            if (_down) st.StartFrame = Time.frameCount; else st.EndFrame = Time.frameCount;
            st.Down = _down;
        }
        Touch[c.Pointer] = st;
        bool startNow = _down && st.StartFrame == Time.frameCount;
        bool endNow = !_down && st.EndFrame == Time.frameCount;
        bool was = _down ? !startNow : endNow;
        t.active = true;
        t.WasDown = was;
        t.IsDown = _down;
        t.TouchStart = startNow;
        t.TouchEnd = endNow;
        t.ScreenPosition = new Vector2(screen.x, screen.y);
        t.Position = world;
        if (startNow) { t.DownAt = world; t.ScreenDownAt = new Vector2(screen.x, screen.y); }
        if (!_loggedInject)
        {
            _loggedInject = true;
            Plugin.Instance.Log.LogInfo($"[mouse] first injection: screen={Screen.width}x{Screen.height} cam={cam.name} pointer=({Norm.x:F3},{Norm.y:F3}) world=({world.x:F2},{world.y:F2})");
        }
    }
}

[HarmonyPatch(typeof(Controller), nameof(Controller.Update))]
internal static class ControllerUpdatePatch
{
    public static void Postfix(Controller __instance)
    {
        if (!VMouse.Active || !Safety.Allowed) return;
        try { VMouse.Inject(__instance); }
        catch (Exception e) { Acts.WarnOnce("vmouse-inject", $"virtual mouse: {e.Message}"); }
    }
}

internal record UiRect(float x, float y, float w, float h, bool active);

/// <summary>Position of the interface elements on screen (normalised), so the agent knows where to click. Read-only.</summary>
internal static class UiInfo
{
    private static T? Try<T>(Func<T> f) { try { return f(); } catch { return default; } }

    /// <summary>Clickable images of the Spirit Guide panel (role "Influencer"): world objects around the ghost, outside the minigame's hierarchy.</summary>
    internal static List<SpiritGuideImageButton> SpiritImages()
    {
        var list = new List<SpiritGuideImageButton>();
        try
        {
            var mg = Minigame.Instance;
            if (mg == null || mg.TryCast<SpiritGuidePanelMinigame>() == null) return list;
            foreach (var b in UnityEngine.Object.FindObjectsOfType<SpiritGuideImageButton>())
                if (b != null && b.isActiveAndEnabled && b.gameObject.activeInHierarchy) list.Add(b);
        }
        catch { }
        return list;
    }

    private static int MyIndex(SpiritGuideImageButton b) { try { return b.myIndex; } catch { return -1; } }

    /// <summary>Rectangle on screen (normalised) of a uGUI object (RectTransform), through the Canvas camera.</summary>
    internal static UiRect? UguiRect(Component? c)
    {
        if (c == null) return null;
        try
        {
            var rt = c.GetComponent<RectTransform>();
            if (rt == null) return null;
            var canvas = c.GetComponentInParent<Canvas>();
            Camera? cam = canvas != null && canvas.renderMode != RenderMode.ScreenSpaceOverlay ? canvas.worldCamera : null;
            if (cam == null && canvas != null && canvas.renderMode != RenderMode.ScreenSpaceOverlay) cam = CameraFor(c.gameObject);
            var corners = new Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<Vector3>(4);
            rt.GetWorldCorners(corners);
            float x0 = float.MaxValue, y0 = float.MaxValue, x1 = float.MinValue, y1 = float.MinValue;
            for (int i = 0; i < 4; i++)
            {
                var sp = RectTransformUtility.WorldToScreenPoint(cam, corners[i]);
                x0 = Mathf.Min(x0, sp.x); x1 = Mathf.Max(x1, sp.x); y0 = Mathf.Min(y0, sp.y); y1 = Mathf.Max(y1, sp.y);
            }
            float w = Screen.width, h = Screen.height;
            return new UiRect((x0 + x1) / 2f / w, 1f - (y0 + y1) / 2f / h, (x1 - x0) / w, (y1 - y0) / h, c.gameObject.activeInHierarchy);
        }
        catch { return null; }
    }

    internal static bool IsUnder(Transform t, List<SpiritGuideImageButton> roots)
    {
        foreach (var r in roots) if (r != null && t.IsChildOf(r.transform)) return true;
        return false;
    }

    internal static Camera? CameraFor(GameObject go)
    {
        // The minigames and the HUD are children of the camera that draws them (they move with it): that is the right camera, even if another one also sees the layer.
        foreach (var cam in Camera.allCameras)
            if (cam != null && cam.isActiveAndEnabled && go.transform.IsChildOf(cam.transform)) return cam;
        Camera? best = null;
        foreach (var cam in Camera.allCameras)
        {
            if (cam == null || !cam.isActiveAndEnabled || (cam.cullingMask & (1 << go.layer)) == 0) continue;
            if (best == null || cam.depth > best.depth) best = cam;
        }
        return best ?? Camera.main;
    }

    /// <summary>Rectangle on screen, normalised (x, y = centre; w, h = size; origin at the top-left corner).</summary>
    internal static UiRect? Rect(Component? c)
    {
        if (c == null) return null;
        try
        {
            var go = c.gameObject;
            var cam = CameraFor(go);
            if (cam == null) return null;
            Bounds b;
            var col = c.GetComponent<Collider2D>();
            if (col != null) b = col.bounds;
            else
            {
                var r = c.GetComponentInChildren<Renderer>();
                b = r != null ? r.bounds : new Bounds(c.transform.position, Vector3.zero);
            }
            var lo = cam.WorldToScreenPoint(b.min);
            var hi = cam.WorldToScreenPoint(b.max);
            float w = Screen.width, h = Screen.height;
            float x0 = Mathf.Min(lo.x, hi.x), x1 = Mathf.Max(lo.x, hi.x), y0 = Mathf.Min(lo.y, hi.y), y1 = Mathf.Max(lo.y, hi.y);
            return new UiRect((x0 + x1) / 2f / w, 1f - (y0 + y1) / 2f / h, (x1 - x0) / w, (y1 - y0) / h, go.activeInHierarchy);
        }
        catch { return null; }
    }

    internal static UiRect? Rect(GameObject? go) => go == null ? null : Rect(go.transform);

    /// <summary>Clickable elements of the open interface (minigame, Spirit Guide panel, vent arrows or meeting), for the environment's `ui` observation.
    /// kind (= UI_KINDS in src/amongus_rl/layout.py): 1 button, 2 minigame area, 3 portrait, 4 confirm, 5 skip, 6 proceed, 7 cancel, 8 meeting ability, 9 Judge overrule.</summary>
    internal static List<object> Elements()
    {
        var list = new List<object>();
        void Add(string name, int kind, UiRect? r)
        {
            if (r != null && r.active && r.w > 0 && r.h > 0 && list.Count < 32) list.Add(new { name, kind, r.x, r.y, r.w, r.h });
        }
        try
        {
            var mg = Minigame.Instance;
            if (mg != null)
                foreach (var col in mg.GetComponentsInChildren<Collider2D>())
                {
                    if (col == null || !col.enabled || !col.gameObject.activeInHierarchy || col.gameObject.name.Contains("BackgroundClose") || col.gameObject.name.Contains("OutsideClose")) continue;
                    Add(col.gameObject.name, col.GetComponent<PassiveButton>() != null ? 1 : 2, Rect(col));
                }
            foreach (var img in SpiritImages())
                Add("SpiritGuideImage", 1, UguiRect(img));
            if (VMouse.InVent()) // the arrows to the neighbouring vents (the game's own vent buttons)
                foreach (var arrow in Vent.currentVent.Buttons)
                    if (arrow != null && arrow.isActiveAndEnabled) Add("vent_arrow", 1, Rect(arrow.transform));
            var m = MeetingHud.Instance;
            if (m != null)
            {
                foreach (var a in m.playerStates)
                {
                    if (a == null || a.AmDead) continue;
                    int pid = -1;
                    foreach (var pc in PlayerControl.AllPlayerControls) if (a.PlayerId == pc.PlayerId) { pid = pc.PlayerId; break; }
                    Add($"player_{pid}", 3, Rect(a.PlayerButton));
                    Add($"confirm_{pid}", 4, Rect(a.ConfirmButton));
                    Add($"cancel_{pid}", 7, Rect(a.CancelButton));
                    Add($"overrule_{pid}", 9, Rect(a.JudgeOverruleButton)); // Judge: appears next to the chosen portrait, when the game allows it (tasks done, with a use left)
                }
                Add("skip", 5, Rect(m.SkipVoteButton));
                Add("proceed", 6, Rect(m.ProceedButtonUi));
                Add("meeting_ability", 8, Rect(m.MeetingAbilityButton));
            }
        }
        catch { }
        return list;
    }

    /// <summary>What the game's button manager sees (virtual mouse diagnostics).</summary>
    internal static object? ButtonManager()
    {
        try
        {
            var pbm = DestroyableSingleton<PassiveButtonManager>.Instance;
            if (pbm == null) return null;
            string? over = null;
            try { over = pbm.currentOver != null ? pbm.currentOver.gameObject.name : null; } catch { }
            string? touch = null;
            try { touch = Controller.currentTouchType.ToString(); } catch { }
            string? cam = null; int buttons = -1; string? hudCam = null; string? meetingBtnCam = null; float[]? hoverWorld = null; float[]? touchWorld = null;
            try { cam = pbm.controller.mainCam != null ? pbm.controller.mainCam.name : "null"; } catch { }
            try { buttons = pbm.Buttons.Count; } catch { }
            try { hudCam = Acts.Hud().UICamera != null ? Acts.Hud().UICamera.name : "null"; } catch { }
            try { var hp = pbm.controller.HoverPosition; hoverWorld = new[] { hp.x, hp.y }; } catch { }
            try { var tp = pbm.controller.GetTouch(0).Position; touchWorld = new[] { tp.x, tp.y }; } catch { }
            try
            {
                var m = MeetingHud.Instance;
                if (m != null && m.playerStates.Length > 0) { var c = CameraFor(m.playerStates[0].PlayerButton.gameObject); meetingBtnCam = c != null ? c.name : "null"; }
            }
            catch { }
            bool? pbmDown = null; float[]? pbmScreen = null; int? touchCount = null;
            try { var t0 = pbm.controller.Touches[0]; pbmDown = t0.IsDown; pbmScreen = new[] { t0.ScreenPosition.x, t0.ScreenPosition.y }; touchCount = pbm.controller.Touches.Length; } catch { }
            return new { over, touch_type = touch, pbm_injects = VMouse.PbmInjects, other_injects = VMouse.OtherInjects, pbm_touch_down = pbmDown, pbm_touch_screen = pbmScreen, touches = touchCount, pbm_cam = cam, registered = buttons, hud_cam = hudCam, meeting_button_cam = meetingBtnCam, main_cam = Camera.main != null ? Camera.main.name : null, hover_world = hoverWorld, touch_world = touchWorld };
        }
        catch { return null; }
    }

    /// <summary>Drag diagnostics: state of the main touch on the card minigame's controller.</summary>
    internal static object? CardDiag()
    {
        try
        {
            var cs = Minigame.Instance != null ? Minigame.Instance.TryCast<CardSlideGame>() : null;
            if (cs == null) return null;
            var c = cs.myController;
            var t = c.Touches[0];
            return new
            {
                is_down = t.IsDown, was_down = t.WasDown, touch_start = t.TouchStart, touch_end = t.TouchEnd, drag_state = t.dragState.ToString(), active = t.active,
                pos = new[] { t.Position.x, t.Position.y }, down_at = new[] { t.DownAt.x, t.DownAt.y },
                drag_pos = new[] { c.DragPosition.x, c.DragPosition.y }, drag_start = new[] { c.DragStartPosition.x, c.DragStartPosition.y },
                am_touching = c.amTouching != null ? c.amTouching.name : null, main_touch_index = Controller.mainTouchIndex, max_touches = Controller.maxTouchCount, game_state = cs.State.ToString(), drag_time = cs.dragTime, moving = cs.moving, x_range = new[] { cs.XRange.min, cs.XRange.max }, accepted = new[] { cs.AcceptedTime.min, cs.AcceptedTime.max },
                card = new[] { cs.col.transform.position.x, cs.col.transform.position.y }, cam = c.mainCam != null ? c.mainCam.name : null,
            };
        }
        catch (Exception e) { return e.Message; }
    }

    /// <summary>Trash lever diagnostics: handle position, allowed range and touch state.</summary>
    internal static object? GarbageDiag()
    {
        try
        {
            var g = Minigame.Instance != null ? Minigame.Instance.TryCast<EmptyGarbageMinigame>() : null;
            if (g == null) return null;
            var t = g.controller.Touches[0];
            return new
            {
                handle_local = new[] { g.Handle.transform.localPosition.x, g.Handle.transform.localPosition.y }, handle_world = new[] { g.Handle.transform.position.x, g.Handle.transform.position.y },
                range = new[] { g.HandleRange.min, g.HandleRange.max }, finished = g.finished, handle_rect = Rect(g.Handle),
                drag_state = t.dragState.ToString(), is_down = t.IsDown, pos = new[] { t.Position.x, t.Position.y },
                am_touching = g.controller.amTouching != null ? g.controller.amTouching.name : null,
            };
        }
        catch (Exception e) { return e.Message; }
    }

    /// <summary>Diagnostics (`ui_dump`): open minigame, its type and, on the emergency button, the state of the big button.</summary>
    internal static object? Minigame_()
    {
        var mg = Minigame.Instance;
        if (mg == null) return null;
        string type = "?";
        try { type = mg.GetIl2CppType().Name; } catch { }
        object? emergency = null;
        var em = mg.TryCast<EmergencyMinigame>();
        if (em != null)
        {
            string? status = null;
            try { status = em.StatusText?.text; } catch { }
            emergency = new { button_active = em.ButtonActive, state = em.state, status, button = Rect(em.meetingButton) };
        }
        // All the minigame's active colliders (where one can click/drag), with the position on screen.
        var elements = new List<object>();
        try
        {
            foreach (var col in mg.GetComponentsInChildren<Collider2D>())
            {
                if (col == null || !col.enabled || !col.gameObject.activeInHierarchy) continue;
                elements.Add(new { name = col.gameObject.name, passive = col.GetComponent<PassiveButton>() != null, trigger = col.isTrigger, screen = Rect(col) });
                if (elements.Count >= 80) break;
            }
        }
        catch { }
        var spirit = new List<object>();
        try
        {
            foreach (var img in SpiritImages())
            {
                var comps = new List<string>();
                foreach (var c in img.GetComponents<Component>()) { try { comps.Add(c.GetIl2CppType().Name); } catch { } }
                var pb = img.GetComponentInChildren<PassiveButton>();
                spirit.Add(new { name = img.gameObject.name, components = comps, passive = pb != null, screen = UguiRect(img), index = MyIndex(img) });
            }
        }
        catch { }
        return new { type, emergency, elements, spirit_images = spirit };
    }

    /// <summary>Diagnostics (read-only): state of the meeting's ability button (Judge): active, in the hierarchy, can interact, parent chain.</summary>
    private static object? AbilityDetail(ActionButton? b)
    {
        if (b == null) return null;
        var chain = new List<string>();
        try { for (var t = b.transform; t != null && chain.Count < 8; t = t.parent) chain.Add($"{t.name}:{(t.gameObject.activeSelf ? 1 : 0)}"); } catch { }
        return new
        {
            self = Try(() => b.gameObject.activeSelf), hierarchy = Try(() => b.gameObject.activeInHierarchy), enabled = Try(() => b.enabled), can_interact = Try(() => b.CanInteract()),
            cooling = Try(() => b.isCoolingDown), label = Try(() => b.buttonLabelText != null ? b.buttonLabelText.text : null), chain,
            pos = Try(() => new[] { b.transform.position.x, b.transform.position.y, b.transform.position.z }), scale = Try(() => b.transform.lossyScale.x),
        };
    }

    /// <summary>Diagnostics (`ui_dump`): open meeting, its player buttons, confirm, cancel, skip, proceed and the Judge's controls.</summary>
    internal static object? Meeting()
    {
        var m = MeetingHud.Instance;
        if (m == null) return null;
        var players = new List<object>();
        foreach (var a in m.playerStates)
        {
            if (a == null) continue;
            int pid = -1;
            foreach (var pc in PlayerControl.AllPlayerControls) if (a.PlayerId == pc.PlayerId) { pid = pc.PlayerId; break; }
            players.Add(new
            {
                id = $"player_{pid}",
                did_vote = a.DidVote,
                dead = a.AmDead,
                button = Rect(a.PlayerButton),
                confirm = Rect(a.ConfirmButton),
                cancel = Rect(a.CancelButton),
                overrule = Rect(a.JudgeOverruleButton),   // Judge: button to overrule this player's vote (read-only)
                overrule_active = Try(() => a.JudgeOverruleButton != null && a.JudgeOverruleButton.gameObject.activeInHierarchy),
                overrule_comms_off = Try(() => a.JudgeOverruleButtonCommsDisable != null && a.JudgeOverruleButtonCommsDisable.activeInHierarchy),
                judge_used = Try(() => a.JudgeUsedLabel != null && a.JudgeUsedLabel.activeInHierarchy),
            });
        }
        return new { state = m.state.ToString(), skip = Rect(m.SkipVoteButton), proceed = Rect(m.ProceedButtonUi), ability = Rect(m.MeetingAbilityButton), judge_uses = Try(() => m.judgeUsesRemaining != null ? m.judgeUsesRemaining.text : null), ability_detail = AbilityDetail(m.MeetingAbilityButton),
                judge_uses_active = Try(() => m.judgeUsesRemaining != null && m.judgeUsesRemaining.gameObject.activeInHierarchy), judge_display = Try(() => m.judgeOverruleDisplay != null && m.judgeOverruleDisplay.activeInHierarchy), judge_queue = Try(() => m.judgeOverrulesQueue.Count), was_overruled = Try(() => m.wasOverruled), players };
    }
}
