// BepInEx 6 (IL2CPP) mod: a bridge between Among Us and the Python environment (src/amongus_rl/protocol.py).
// The game is the original; the mod only reads the state and applies actions through the game's own code paths.
// Game type/member names: check with tools/interop-dump against the interop assemblies of the pinned version.
//
// What is in this file, in order:
//   Plugin            entry point: configuration file entries (BepInEx/config/dev.amongus-rl.mod.cfg), Harmony patches, socket thread
//   Rt                the values in use right now (configuration + what Python asked at reset); back to the configuration when Python leaves
//   Pending, Server   the socket: one JSON line per request on 127.0.0.1, served one at a time by the main thread
//   Ticker            the per-frame pump on Unity's main thread: serves requests, times each step in physics ticks, pauses the game
//                     between steps, admin operations (`Admin`), the state JSON (`StateJson`) and the dummies' kill/report
//   MinPlayersPatch, Control, DummyMove, MovePatch            minimum players option, movement commands, the per-tick hook
//   LocalServer, IsBannedPatch, BanPointsPatch                the leave-penalty bypass (local server only; on by default, [Safety] IgnoreBanOnLocalServer)
//   Dummies, ClearUnusedCosmeticsPatch                        creation of dummy players
//   UiAuto, EndGamePatch, TickerHudFallback                   menu automation for the match director, end-of-match hook, fallback pump hook
//   AutoMeeting, AutoMinigame                                 meeting and minigame aids for what nobody clicks (configurable, see their summaries)
//   Perf                                                      per-step timing diagnostics (off by default)
//   Safety, StampBehaviour, Stamp                             Innersloth's mod policy: official-server lock and the visible stamp
//   TaskRecorder, TaskBeginPatch, TaskClosePatch, TaskForceClosePatch, AssistTasks   task-duration recorder and the assisted levels
// tests/test_mod_*.py read this file (no game needed) to lock the rule-preserving defaults, the pause policy and the mod-policy safeguards.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using BepInEx;
using BepInEx.Unity.IL2CPP;
using HarmonyLib;
using UnityEngine;

namespace AmongUsRL;

[BepInPlugin(Id, "AmongUsRL", Version)]
public class Plugin : BasePlugin
{
    public const string Id = "dev.amongus-rl.mod";
    public const string Version = "0.2.0";

    public const int ProtocolVersion = 2;
    /// <summary>TCP port of the bridge. 7777 unless the environment variable AMONGUSRL_PORT says otherwise (several game copies on one machine, each with its own port).</summary>
    public static readonly int Port = int.TryParse(Environment.GetEnvironmentVariable("AMONGUSRL_PORT"), out var envPort) && envPort > 0 && envPort < 65536 ? envPort : 7777;

    // Notice required by Innersloth's mod policy: visible stamp + not affiliated.
    public const string Disclaimer = "AmongUsRL (research, not affiliated with or endorsed by Innersloth)";

    internal static Plugin Instance = null!;

    // Configurable in BepInEx/config/dev.amongus-rl.mod.cfg
    internal static BepInEx.Configuration.ConfigEntry<int> MinPlayersOverride = null!;
    internal static BepInEx.Configuration.ConfigEntry<int> FixedUpdatesPerStep = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> PauseBetweenSteps = null!;
    internal static BepInEx.Configuration.ConfigEntry<float> TimeScale = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> UncapFrameRate = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> MuteAudio = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> ExactFastSteps = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> DisableGameEnd = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> SkipCountdown = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> AutoVote = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> IgnoreBan = null!;
    internal static BepInEx.Configuration.ConfigEntry<string> StampText = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> ShowStampText = null!;
    internal static BepInEx.Configuration.ConfigEntry<string> AllowedHosts = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> AutoCloseMinigames = null!;
    internal static BepInEx.Configuration.ConfigEntry<bool> AutoProceed = null!;

    public override void Load()
    {
        Instance = this;
        MinPlayersOverride = Config.Bind("Test", "MinPlayers", 0,
            "0 = leave alone. >0 = forces the host's minimum player count to start a match (research only, private server).");
        AutoCloseMinigames = Config.Bind("Test", "AutoCloseMinigames", false,
            "Lab aid, off by default (Python can turn it on per connection: mod_config auto_close_minigames). true = with Python connected, closes a minigame (emergency button, tasks) that nobody operates, so its window does not trap the player. Not used while the agent plays by mouse (human level, or after its first mouse action) or while an assisted task runs. It changes no rules.");
        StampText = Config.Bind("Stamp", "Text", "AmongUs-RL | modded game (research mod) | not affiliated with or endorsed by Innersloth",
            "Text of the optional text stamp (see ShowText). The game's own mod stamp, required by Innersloth's mod policy, is always shown and has no off switch.");
        ShowStampText = Config.Bind("Stamp", "ShowText", false,
            "true = also draws the text stamp ([Stamp] Text) in the lower-left corner, e.g. for screen recordings. Off by default: the game's own mod stamp (top right) is always shown. When the mod locks itself, a LOCKED notice is drawn whatever this says.");
        AllowedHosts = Config.Bind("Safety", "AllowedHosts", "",
            "Additional PRIVATE servers (comma-separated) where the mod may operate, besides localhost and private networks. Official servers are never allowed.");
        IgnoreBan = Config.Bind("Safety", "IgnoreBanOnLocalServer", true,
            "true (default) = on a LOCAL server (127.0.0.1) the ban points for leaving a match do not grow and do not block hosting (a client penalty, not a game rule). The points are stored on this computer and also count online, so without this every abandoned lab match would penalise your account. It never acts on official servers.");
        AutoVote = Config.Bind("Test", "AutoVote", false,
            "Lab aid, off by default (Python can turn it on per connection: mod_config auto_vote): votes nobody chose change the match. true = with Python connected, the dummies (they have no screen to click on) vote for a random player in meetings, and so does the local player unless it votes by mouse or through the assisted `target` choice.");
        AutoProceed = Config.Bind("Test", "AutoProceed", true,
            "On by default: it stands in for the room host, whose click no client makes here, so a meeting never stalls (mod_config auto_proceed). true = with Python connected, the mod clicks \"Proceed\" by itself after the voting result (the room host's click, which no client makes here). Not used while the agent plays by mouse at the human level.");
        SkipCountdown = Config.Bind("Test", "SkipCountdown", false,
            "true = when starting from Python, skips the 5 s lobby countdown. Default false: keeps the game's normal animation.");
        DisableGameEnd = Config.Bind("Test", "DisableGameEnd", false,
            "true = turns off the end-of-match check (GameManager.ShouldCheckForGameEnd). For testing solo matches; research only, private server.");
        FixedUpdatesPerStep = Config.Bind("Environment", "FixedUpdatesPerStep", 5,
            "Physics ticks (Time.fixedDeltaTime; in this game 1/30 s of game time) per Python 'step'. Deterministic: does not depend on FPS.");
        PauseBetweenSteps = Config.Bind("Environment", "PauseBetweenSteps", true,
            "true = pauses the game (Time.timeScale = 0) between one 'step' and the next, so each step has exactly N ticks regardless of Python's latency. The environment always sets it explicitly (off with realtime=True).");
        TimeScale = Config.Bind("Test", "TimeScale", 1f,
            "Game time speed (Time.timeScale). 1 = normal. Test 2: speed up training. Research only, private server.");
        UncapFrameRate = Config.Bind("Test", "UncapFrameRate", false,
            "true = no FPS limit and no vsync (needed for very accelerated time).");
        MuteAudio = Config.Bind("Test", "MuteAudio", false,
            "true = the game's audio is switched off (nothing to listen to in training; saves the audio mixing work). Python can also ask for it at reset (`mute_audio`).");
        ExactFastSteps = Config.Bind("Test", "ExactFastSteps", true,
            "true = with the strict pause and a speed above 1x, every step runs as exactly N physics ticks AND N ticks of the game clock, as fast as the computer can (Time.captureFramerate); false = the old way (the speed is a time scale, steps can run a few ticks long).");
        Rt.Reset();
        var harmony = new Harmony(Id);
        harmony.PatchAll();
        Trace.Install(harmony);
        new Thread(Server.Run) { IsBackground = true, Name = "AmongUsRL-socket" }.Start();
        Log.LogInfo($"{Disclaimer} loaded, port {Port}");
    }
}

/// <summary>
/// Values in use right now. They start equal to the configuration (file), but the adjustments requested by Python (reset with time_scale etc.)
/// change only these fields: they are NOT written to the file and go back to the configuration when Python disconnects.
/// </summary>
internal static class Rt
{
    public static float TimeScale;
    public static bool Uncap;
    public static bool MuteAudio;
    public static bool SkipCountdown;
    public static bool ExactFast;
    public static int FixedUpdates;
    public static bool Pause;
    public static bool DisableEnd;
    public static bool AutoVote, AutoProceed, AutoCloseMinigames;   // the meeting and minigame aids (configuration defaults, adjustable per connection)
    /// <summary>Human interface: the agent operates minigames, voting and "Proceed" by itself (mouse). Turns off the AutoCloseMinigames/AutoProceed/AutoVote aids for the local player.</summary>
    public static bool HumanUi;
    /// <summary>DEMONSTRATION: draws the virtual pointer on screen (red target; larger when pressed) and a text at the top. Does not change the game.</summary>
    public static bool ShowPointer;
    public static string DemoLabel = "";

    public static void Reset()
    {
        TimeScale = Plugin.TimeScale.Value;
        Uncap = Plugin.UncapFrameRate.Value;
        MuteAudio = Plugin.MuteAudio.Value;
        SkipCountdown = Plugin.SkipCountdown.Value;
        ExactFast = Plugin.ExactFastSteps.Value;
        FixedUpdates = Plugin.FixedUpdatesPerStep.Value;
        Pause = Plugin.PauseBetweenSteps.Value;
        DisableEnd = Plugin.DisableGameEnd.Value;
        AutoVote = Plugin.AutoVote.Value;
        AutoProceed = Plugin.AutoProceed.Value;
        AutoCloseMinigames = Plugin.AutoCloseMinigames.Value;
        HumanUi = false;
        ShowPointer = false;
        DemoLabel = "";
    }
}

/// <summary>Request coming from Python, executed on Unity's main thread.</summary>
internal sealed class Pending
{
    public JsonElement Message;
    public long Enqueued; // when the socket read the line (performance diagnostics)
    public string? Reply;
    public readonly ManualResetEventSlim Done = new(false);
}

/// <summary>
/// The bridge socket: TCP on 127.0.0.1 (never another interface), one JSON object per line in each direction (format in src/amongus_rl/protocol.py).
/// The socket thread only parses the line, queues it for the main thread and waits for its reply, so the client is served one request at a time.
/// </summary>
internal static class Server
{
    internal static readonly ConcurrentQueue<Pending> Inbox = new();
    internal static volatile bool ClientGone; // Python disconnected: the Ticker releases the game's pause
    internal static volatile bool Connected;  // a Python client is connected right now

    private const int MaxInvalidLines = 8;   // invalid lines in a row before the connection is closed

    /// <summary>An HTTP request line or header (what a browser sends): the bridge never answers those.</summary>
    internal static bool LooksLikeHttp(string line)
    {
        foreach (var verb in new[] { "GET ", "POST ", "PUT ", "OPTIONS ", "HEAD ", "DELETE ", "PATCH ", "CONNECT " })
            if (line.StartsWith(verb, StringComparison.Ordinal)) return true;
        return line.Contains(" HTTP/1.", StringComparison.Ordinal) || line.StartsWith("Host:", StringComparison.OrdinalIgnoreCase) || line.StartsWith("Origin:", StringComparison.OrdinalIgnoreCase);
    }

    // Socket on a background thread; only the main thread touches Unity (see Ticker.Update).
    public static void Run()
    {
        var listener = new TcpListener(IPAddress.Loopback, Plugin.Port);
        listener.Start();
        while (true)
        {
            try
            {
                using var client = listener.AcceptTcpClient();
                client.NoDelay = true; // short question-and-answer exchange: no waiting for packet coalescing (Nagle)
                ClientGone = false;
                Connected = true;
                using var stream = client.GetStream();
                using var reader = new StreamReader(stream, Encoding.UTF8);
                using var writer = new StreamWriter(stream, new UTF8Encoding(false), 1 << 16) { AutoFlush = true, NewLine = "\n" };
                string? line;
                int invalid = 0;
                while ((line = reader.ReadLine()) != null)
                {
                    // A web page can send a request to 127.0.0.1 too: an HTTP request line means a browser, never Python. Close it before reading its body.
                    if (LooksLikeHttp(line)) { Plugin.Instance.Log.LogWarning("[socket] an HTTP request reached the bridge (a web page?): connection closed"); break; }
                    JsonElement msg;
                    try
                    {
                        using var doc = JsonDocument.Parse(line);
                        msg = doc.RootElement.Clone();
                    }
                    catch (JsonException e)
                    {
                        writer.WriteLine(ErrorReply($"invalid JSON line: {e.Message}")); // answer, like the fake mod: the client stays connected
                        if (++invalid >= MaxInvalidLines) break;                       // ...but not forever: something that is not our client
                        continue;
                    }
                    var type = msg.ValueKind == JsonValueKind.Object && msg.TryGetProperty("type", out var jt) && jt.ValueKind == JsonValueKind.String ? jt.GetString() : null;
                    if (type == null) { writer.WriteLine(ErrorReply("the message is not a JSON object with a string \"type\"")); if (++invalid >= MaxInvalidLines) break; continue; }
                    invalid = 0;
                    if (type == "close") break;
                    var p = new Pending { Message = msg, Enqueued = Perf.Now() };
                    Inbox.Enqueue(p);
                    p.Done.Wait();
                    writer.WriteLine(p.Reply);
                    Perf.ReplyWritten = Perf.Now();
                }
            }
            catch (Exception e) // connection cut etc.: does not bring the server down
            {
                Plugin.Instance.Log.LogWarning($"[socket] {e.GetType().Name}: {e.Message}");
            }
            ClientGone = true;
            Connected = false;
        }
    }

    internal static string ErrorReply(string message) => JsonSerializer.Serialize(new { type = "error", message });
}

/// <summary>
/// Runs once per frame on the main thread and serves the requests (only the main thread touches Unity).
/// Life of a `step`: <see cref="Postfix"/> takes the request, applies the actions and lets the game run; <see cref="OnFixedTick"/> (called on every physics tick of the
/// local player) counts N ticks; <see cref="Complete"/> builds the state, replies and, in the strict mode, freezes the game (Time.timeScale = 0) until the next step.
/// Every other request (`hello`, `reset`, `admin`) is answered in the same frame.
/// </summary>
[HarmonyPatch(typeof(AmongUsClient), nameof(AmongUsClient.Update))] // persistent: runs in the menu, lobby, match and end
internal static class Ticker
{
    private static string _lastPhase = "";
    private static Pending? _current;   // the `step` being run (its reply is sent when its ticks are done)
    private static int _ticksLeft;
    private static float _deadline;
    internal static int StepCount; // steps completed since the last 'reset'; it is the state's "tick"
    private static bool _held;      // game paused waiting for the next 'step'
    private static bool _wasScaled;
    private static bool _restored;
    private static float _nextStateLog;
    private static bool _uncapped;
    private static int _origVSync;
    private static int _origFps;
    private static bool _endForced; // the mod turned off the end-of-match check
    private static float _heldFixedTime = -1f;   // Time.fixedTime of the physics iteration that completed the step
    private static bool _introPending;              // match started and the introduction has not ended yet
    // Ticks left in the SAME physics iteration still belong to the step. Every player's FixedUpdate runs in that iteration, in an arbitrary order: whoever ran after the local player
    // (the one that completes the step) used to lose the last tick of each step (dummies walked and counted cooldowns at 4/5 of the local player's speed). Only LATER iterations are "held".
    internal static bool Held => _held && Time.fixedTime > _heldFixedTime + 0.001f;

    // Called by the `reset` operation: the game is frozen exactly where the match is, until the first step arrives (the Python side may take seconds to build its bots).
    private static void HoldAfterReset()
    {
        _held = true;
        _heldFixedTime = -1f;
        Time.timeScale = 0f;
    }

    // PAUSE POLICY (strict mode, the default): after each step the game stays frozen until the next step arrives, however long Python takes (no timeout). Only two things let
    // game time pass between steps: the operations listed in `ReleasingOps` (they change the room or the world, so the game has to run for Python to see the effect:
    // start a match, play again, leave, lab shortcuts...) and the explicit `release` operation (the match director's waits). Both last until the next step, which freezes the game again.
    // Queries (`status`, `tasks_report`, `map_geometry`, `frame`...) never release it. With `PauseBetweenSteps = false` (the environment's `realtime=True`) the game never waits.
    internal static void Release()
    {
        if (!_held) return;
        _held = false;
        Time.timeScale = Rt.TimeScale;
        Plugin.Instance.Log.LogInfo($"[pause] released by an operation; timeScale={Time.timeScale}");
    }

    private static float _origMaxDelta = -1f;   // the game's own Time.maximumDeltaTime (restored outside the strict mode)

    // EXACT FAST STEPS. Above 1x the game used to advance by (speed x frame time) per frame, so the last frame of a step could run a few ticks past the step (Unity runs every physics tick that fits
    // in the frame; the ones after the step's end run uncounted: measured up to +3 ticks at 32x, and ever worse above). With `Time.captureFramerate` Unity advances EXACTLY 1/rate seconds per frame
    // and does not wait for real time, so with rate = 1/tick every frame is one tick: a step of N ticks is N frames, exact at any speed, as fast as the computer runs the frames.
    // Only while a step is running (the director's waits, room creation and the match intro keep the requested time scale: creating a room at high speed drops the local connection).
    private static bool CaptureActive() => Rt.ExactFast && Rt.Pause && Server.Connected && Rt.TimeScale > 1f && _current != null;

    /// <summary>The Time.timeScale that goes with the running step: 1 under frame capture (the capture is the speed), else the requested one.</summary>
    private static float Scale() => CaptureActive() ? 1f : Rt.TimeScale;

    private static void ApplyCapture()
    {
        int want = CaptureActive() ? Mathf.Max(1, Mathf.RoundToInt(1f / Time.fixedDeltaTime)) : 0;
        if (Time.captureFramerate != want) Time.captureFramerate = want;
    }

    private static bool _audioMuted;

    // The game's audio off (opt-in: `Rt.MuteAudio`): nothing to listen to in training, and the audio mixing is work the game does every frame.
    private static void ApplyAudio()
    {
        if (Rt.MuteAudio == _audioMuted) return;
        _audioMuted = Rt.MuteAudio;
        AudioListener.volume = _audioMuted ? 0f : 1f;
        AudioListener.pause = _audioMuted;
        Plugin.Instance.Log.LogInfo($"[audio] {(_audioMuted ? "muted" : "restored")}");
    }

    // Every frame: audio, the per-frame time limit, the return to the configuration when Python leaves, and Time.timeScale (0 while held between steps,
    // otherwise the requested scale; at 1x the game's own value is left alone). The step itself also sets Time.timeScale when it starts and completes.
    private static void ApplyTimeScale()
    {
        ApplyAudio();
        // Safety net for speeds so high that even a short frame would hold several ticks: in strict mode (with Python connected) a frame may advance the game by one physics tick at most, so a
        // step is exact; the cost is that the speed cannot exceed one tick per frame. Outside that (a person playing, the realtime mode) the game's own limit is left alone.
        if (_origMaxDelta < 0f) _origMaxDelta = Time.maximumDeltaTime;
        var wantMax = Rt.Pause && Server.Connected ? Time.fixedDeltaTime : _origMaxDelta;
        if (Math.Abs(Time.maximumDeltaTime - wantMax) > 1e-6f) Time.maximumDeltaTime = wantMax;

        // Python disconnected: release the game and RETURN time to normal (there is no idle timeout, see the pause policy above).
        if (Server.ClientGone && !_restored)
        {
            // Python left: everything goes back to the file configuration (normal speed etc.) and the pause is released.
            Rt.Reset();
            Perf.On = false;
            AssistTasks.Disable();
            VMouse.Disable();
            _held = false;
            _wasScaled = false;
            Time.timeScale = Rt.TimeScale;
            _restored = true;
            Plugin.Instance.Log.LogInfo($"[pause] Python disconnected: values go back to the configuration (timeScale={Rt.TimeScale})");
        }
        else if (!Server.ClientGone) _restored = false;
        if (_held && Server.ClientGone)   // no timeout: a slow Python (a long learning update, a hiccup) must not let the game run on its own
        {
            _held = false;
            Time.timeScale = Rt.TimeScale;
            Plugin.Instance.Log.LogInfo($"[pause] released; timeScale={Time.timeScale}");
        }
        if (_held) { Time.timeScale = 0f; return; }
        var d = Scale();
        if (d != 1f || _wasScaled) { Time.timeScale = d; _wasScaled = d != 1f; }
    }

    private static readonly (int x, int y)[] MoveVectors =
        { (0, 0), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1) }; // = protocol.MOVE_VECTORS

    // lobby | playing | meeting | ended | menu (outside any room). See protocol.py.
    internal static string CurrentPhase()
    {
        var p = RawPhase();
        // After the game decides the winner, the phase is "ended" until the lobby/new match (Python needs to see the end).
        if (EndGamePatch.Winner != null && p != "lobby" && p != "menu") return "ended";
        return p;
    }

    private static string RawPhase()
    {
        if (MeetingHud.Instance != null) return "meeting";
        if (ShipStatus.Instance != null) return "playing";
        if (LobbyBehaviour.Instance != null) return "lobby";
        var client = AmongUsClient.Instance;
        if (client != null && client.GameState == InnerNet.InnerNetClient.GameStates.Ended) return "ended";
        return "menu";
    }

    private static int _lastPumpFrame = -1;
    private static bool _lockedHandled;

    // Safety lock: outside a local/private server the mod does NOT operate (no control, no automation, no useful socket).
    private static bool HandleLock()
    {
        if (Safety.Allowed) { _lockedHandled = false; return false; }
        if (!_lockedHandled)
        {
            _lockedHandled = true;
            Plugin.Instance.Log.LogWarning($"[lock] mod BLOCKED: {Safety.Why}. It only operates in Local/Practice mode or on a local/private server.");
            if (_current != null) { _current.Reply = LockedReply(); _current.Done.Set(); _current = null; }
            Rt.Reset(); _held = false; _wasScaled = false; Time.timeScale = 1f;
        }
        while (Server.Inbox.TryDequeue(out var p)) { p.Reply = LockedReply(); p.Done.Set(); }
        return true;
    }

    private static string LockedReply() => JsonSerializer.Serialize(new { type = "error", message = $"blocked: {Safety.Why}" });

    public static void Postfix()
    {
        // Two hooks (AmongUsClient.Update and HudManager.Update, the latter as a fallback) call this method: it runs only once per frame.
        if (_lastPumpFrame == Time.frameCount) return;
        _lastPumpFrame = Time.frameCount;

        Stamp.Ensure();            // our IMGUI layer: the optional text stamp, the LOCKED notice, the demo overlay
        OfficialStamp.Ensure();    // the game's own mod stamp (mod policy), always on
        if (HandleLock()) return;  // official/public server: the mod does not operate

        UiAuto.Tick();
        VMouse.Tick();
        AutoMeeting.Tick();
        AutoMinigame.Tick();
        ApplyGameEndSwitch();
        ApplyFrameRateLimit();
        ApplyTimeScale();
        TrackPhase();
        LogStatePeriodically();
        ServeNextRequest();
    }

    // The `DisableGameEnd` lab option (off by default): turns the game's end-of-match check off, and back on when the option is off again.
    private static void ApplyGameEndSwitch()
    {
        if (Rt.DisableEnd && GameManager.Instance != null && GameManager.Instance.ShouldCheckForGameEnd)
        {
            GameManager.Instance.ShouldCheckForGameEnd = false;
            _endForced = true;
        }
        else if (!Rt.DisableEnd && _endForced)
        {
            // Return to normal (the match may end by itself) ONLY if a match is in progress. In the lobby/menu the game keeps the check off: turning it on there makes the
            // new lobby's GameManager (no impostors) end the "match" right away via CrewmatesByVote (a victory screen right after creating the room).
            var ph = CurrentPhase();
            if (GameManager.Instance != null && (ph == "playing" || ph == "meeting")) GameManager.Instance.ShouldCheckForGameEnd = true;
            _endForced = false;
        }
    }

    private static void ApplyFrameRateLimit()
    {
        // A frame holds speed x frame-time of game time. With the frame rate capped (60 fps) that is several physics ticks at speeds above 1x, and a step (N ticks) ended up a few
        // ticks late (measured: +1 tick at 4x, +3 at 8x; none with the frame rate uncapped). So in the strict mode a speed above 1x always uncaps the frame rate: every step then
        // covers the same game time at every speed, and the game runs faster too.
        bool uncap = Rt.Uncap || (Rt.Pause && Rt.TimeScale > 1f);
        if (uncap)
        {
            if (!_uncapped) { _origVSync = QualitySettings.vSyncCount; _origFps = Application.targetFrameRate; _uncapped = true; }
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
        }
        else if (_uncapped) // fast mode is over: give back the game's original vsync and FPS limit
        {
            QualitySettings.vSyncCount = _origVSync;
            Application.targetFrameRate = _origFps;
            _uncapped = false;
            Plugin.Instance.Log.LogInfo($"[pause] frame limit restored (vsync={_origVSync}, fps={_origFps})");
        }
    }

    // Phase changes: clears the previous match's result, and starts the dummies' kill cooldown when the introduction or a meeting ends.
    private static void TrackPhase()
    {
        var phase = CurrentPhase();
        if (phase != _lastPhase)
        {
            Plugin.Instance.Log.LogInfo($"[phase] {_lastPhase} -> {phase}");
            if (phase == "playing" || (phase == "lobby" && EndGamePatch.Seen)) EndGamePatch.Clear();
            if (phase == "playing" && _lastPhase != "meeting") { _introPending = true; RewardFacts.OnMatchStart(); }   // match start: the dummies' cooldown starts when the introduction ends
            if (phase == "playing" && _lastPhase == "meeting") Dummies.OnMeetingEnd();
            if (phase != "playing" && phase != "meeting") _introPending = false;
            _lastPhase = phase;
        }
        if (_introPending && phase == "playing" && PlayerControl.LocalPlayer != null && PlayerControl.LocalPlayer.CanMove) { _introPending = false; Dummies.OnMatchStart(); }
    }

    // Diagnostics: every ~2 s of real time, writes the state to the BepInEx log (the "[test A]" lines).
    private static void LogStatePeriodically()
    {
        if (Time.unscaledTime >= _nextStateLog && PlayerControl.AllPlayerControls != null && PlayerControl.AllPlayerControls.Count > 0)
        {
            _nextStateLog = Time.unscaledTime + 2f; // by real time (it used to be by frames: at >1000 fps it wrote dozens of times per second)
            Plugin.Instance.Log.LogInfo("[test A] " + StateJson());
        }
    }

    // One request at a time (the Python client waits for the reply before sending another). A `step` stays in `_current` until its ticks are done (Complete).
    private static void ServeNextRequest()
    {
        if (_current == null && Server.Inbox.TryDequeue(out var p))
        {
            try
            {
                var tDeq = Perf.Now();
                p.Reply = Handle(p.Message, out var wait);
                if (!wait && CurrentPhase() == "ended") EndGamePatch.Seen = true;
                if (wait)
                {
                    Perf.StepStart(tDeq, p.Enqueued);
                    _current = p;
                    _ticksLeft = Math.Max(1, Rt.FixedUpdates);
                    _deadline = Time.unscaledTime + 2f; // safety net in case physics stops
                    _held = false;
                    Time.timeScale = Scale(); // resume the game to run the N ticks (under frame capture: 1, one tick per frame)
                    ApplyCapture();
                }
            }
            catch (Exception e) { p.Reply = JsonSerializer.Serialize(new { type = "error", message = e.ToString() }); }
            if (_current != p) p.Done.Set();
        }
        else if (_current != null && Time.unscaledTime > _deadline)
        {
            Complete(byDeadline: true);
        }
    }

    // Called on every physics tick of the local player (see MovePatch): counts the game time of the step.
    internal static void OnFixedTick()
    {
        if (_current != null)
        {
            if (_ticksLeft > 0) _ticksLeft--;
            if (_ticksLeft <= 0 && !VMouse.Busy) Complete(); // click in progress: waits for its frames (the 2 s deadline protects)
        }
    }

    // The step's ticks are done (or its 2 s deadline passed): reply with the state and, in the strict mode, freeze the game until the next step.
    private static void Complete(bool byDeadline = false)
    {
        StepCount++; // before the state: its "tick" counts this step
        var tState = Perf.Now();
        string reply;
        try { reply = StateJson(); } // state after N physics ticks with the action applied
        catch (Exception e)
        {
            // A character can exist for a moment without its player data (joining, or being destroyed): try again on the next physics tick. At the 2 s
            // deadline, answer with an error rather than leave Python waiting for a reply that never comes.
            if (!byDeadline) { StepCount--; Acts.WarnOnce("state-retry", $"[step] the game state could not be read yet, retrying on the next tick: {e.Message}"); return; }
            reply = JsonSerializer.Serialize(new { type = "error", message = $"could not read the game state: {e.Message}" });
        }
        _current!.Reply = reply;
        Perf.StepDone(tState, byDeadline);
        if (CurrentPhase() == "ended") EndGamePatch.Seen = true;
        _current.Done.Set();
        _current = null;
        if (Rt.Pause)
        {
            _held = true;
            _heldFixedTime = Time.fixedTime;
            Time.timeScale = 0f; // freeze right away: the next step only starts when Python sends it
        }
        ApplyCapture();   // the step is over: frame capture off (it follows `_current`)
    }

    // Players this client can command: the local one and the dummy players (isDummy, e.g. Freeplay).
    // Players of OTHER clients are not controllable from here (the server/the other client decides).
    internal static bool Controllable(PlayerControl pc) => pc.AmOwner || pc.isDummy;

    internal static IEnumerable<PlayerControl> AllPlayers()
    {
        var list = PlayerControl.AllPlayerControls;
        if (list == null) yield break; // in the main menu there are no players
        foreach (var p in list) yield return p;
    }

    internal static PlayerControl? FindPlayerById(string key) => FindPlayer(key);

    internal static PlayerControl? FindPlayer(string key)
    {
        if (key == "local") return PlayerControl.LocalPlayer;
        foreach (var pc in AllPlayers())
            if ($"player_{pc.PlayerId}" == key) return pc;
        return null;
    }

    private static void ApplyActions(JsonElement actions)
    {
        var me = PlayerControl.LocalPlayer;
        foreach (var kv in actions.EnumerateObject())
        {
            var pc = FindPlayer(kv.Name);
            if (pc == null || !Controllable(pc)) continue; // unknown key or a player we do not control
            var a = kv.Value;
            var mv = MoveVectors[Math.Clamp(a.TryGetProperty("move", out var m) ? m.GetInt32() : 0, 0, 8)];
            var v = new Vector2(mv.x, mv.y);
            Control.Set(pc.PlayerId, v.sqrMagnitude > 0 ? v.normalized : Vector2.zero);
            // Buttons, mouse, chat and menu choices (Actions.cs). The local player uses the HUD; the dummies, the game logic.
            if (me != null && pc.PlayerId == me.PlayerId) Acts.ApplyLocal(pc, a);
            else if (pc.isDummy)
            {
                Acts.ApplyDummy(pc, a);
                if (a.TryGetProperty("buttons", out var bl) && bl.ValueKind == JsonValueKind.Array)
                    foreach (var e in bl.EnumerateArray())
                    {
                        var name = e.GetString();
                        if (name == "kill") DummyInteract(pc, DummyKill);
                        else if (name == "report") DummyInteract(pc, DummyReport);
                        else if (name == "use") NpcTasks.Use(pc);   // the dummy's task (time from the table)
                    }
            }
        }
    }

    // ---- dummy player actions (EXPERIMENTAL: they use the game logic directly) ----
    // Ranges and line of sight come from the GAME (room options and PlayerControl.MaxReportDistance); nothing is invented by the mod.
    private static float KillRange()
    {
        try
        {
            var o = GameOptionsManager.Instance?.currentNormalGameOptions;
            if (o != null) return AmongUs.GameOptions.NormalGameOptionsV12.KillDistances[o.KillDistance];
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[dummies] could not read KillDistance from the room: {e.Message}"); }
        return 1.8f; // fallback (the game's "medium" distance)
    }

    private static bool WallBetween(Vector2 a, Vector2 b) => PhysicsHelpers.AnythingBetween(a, b, Constants.ShipAndObjectsMask, false);
    private const float FallbackKillCooldown = 25f;

    // Kill cooldown configured in the ROOM (a game option). If it cannot be read, use a fallback value.
    internal static float KillCooldownOption()
    {
        try
        {
            var o = GameOptionsManager.Instance?.CurrentGameOptions;
            if (o != null) return o.GetFloat(AmongUs.GameOptions.FloatOptionNames.KillCooldown);
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[dummies] could not read KillCooldown from the room: {e.Message}"); }
        return FallbackKillCooldown;
    }

    private static List<DeadBody> FindBodies()
    {
        var list = new List<DeadBody>();
        foreach (var b in UnityEngine.Object.FindObjectsOfType<DeadBody>()) if (!b.Reported && Try(() => b.myCollider == null || b.myCollider.enabled)) list.Add(b); // dissolved body (Viper): the collider turns off and it can no longer be reported
        return list;
    }

    private static PlayerControl? NearestKillTarget(PlayerControl pc)
    {
        PlayerControl? best = null;
        float bestD = KillRange();
        var me = pc.GetTruePosition();
        foreach (var o in AllPlayers())
        {
            if (o.PlayerId == pc.PlayerId || o.Data == null || o.Data.IsDead) continue;
            if (o.Data.Role != null && o.Data.Role.IsImpostor) continue;
            var d = Vector2.Distance(me, o.GetTruePosition());
            if (d <= bestD && !WallBetween(me, o.GetTruePosition())) { bestD = d; best = o; }
        }
        return best;
    }

    private static DeadBody? NearestBody(PlayerControl pc, List<DeadBody> bodies)
    {
        DeadBody? best = null;
        float bestD = pc.MaxReportDistance;
        var me = pc.GetTruePosition();
        foreach (var b in bodies)
        {
            var d = Vector2.Distance(me, (Vector2)b.transform.position);
            if (d <= bestD && !WallBetween(me, (Vector2)b.transform.position)) { bestD = d; best = b; }
        }
        return best;
    }

    private static int _lastReportStep = -1000;
    internal static void ResetReportPause() => _lastReportStep = -1000;   // the pause counts steps of one episode: a new episode starts with none
    private const int ReportCooldownSteps = 30; // ~5 s of game time: avoids reporting the same body dozens of times before the meeting opens

    internal static Dictionary<string, object> DummyCan(PlayerControl pc, List<DeadBody> bodies)
    {
        var info = pc.Data;
        if (info == null || MeetingHud.Instance != null && (info.IsDead || !AssistTasks.Active)) return Acts.DummyCan(pc, false, false); // meeting: no field actions
        bool kill = !info.IsDead && info.Role != null && info.Role.IsImpostor && pc.killTimer <= 0f && NearestKillTarget(pc) != null;
        bool report = !info.IsDead && StepCount - _lastReportStep >= ReportCooldownSteps && NearestBody(pc, bodies) != null;
        return Acts.DummyCan(pc, kill && MeetingHud.Instance == null, report && MeetingHud.Instance == null, NpcTasks.CanStart(pc));
    }

    private const int DummyReport = 2, DummyKill = 3;   // `kind` of DummyInteract (also the number in its error log line)

    private static void DummyInteract(PlayerControl pc, int kind)
    {
        var log = Plugin.Instance.Log;
        try
        {
            if (MeetingHud.Instance != null) return; // during a meeting nobody kills or reports
            if (kind == DummyKill)
            {
                var info = pc.Data;
                if (info == null || info.IsDead || info.Role == null || !info.Role.IsImpostor || pc.killTimer > 0f) return;
                var target = NearestKillTarget(pc);
                if (target == null) return;
                pc.CmdCheckMurder(target); // official path: the game validates the rules (e.g. Guardian Angel's protection)
                pc.SetKillTimer(KillCooldownOption());
                log.LogInfo($"[dummies] player_{pc.PlayerId} killed player_{target.PlayerId}");
            }
            else if (kind == DummyReport)
            {
                var body = NearestBody(pc, FindBodies());
                if (body == null || pc.Data == null || pc.Data.IsDead || StepCount - _lastReportStep < ReportCooldownSteps) return;
                _lastReportStep = StepCount;
                pc.CmdReportDeadBody(GameData.Instance.GetPlayerById(body.ParentId));
                log.LogInfo($"[dummies] player_{pc.PlayerId} reported the body of player_{body.ParentId}");
            }
        }
        catch (Exception e) { log.LogError($"[dummies] action {kind} of player_{pc.PlayerId} failed: {e.Message}"); }
    }

    private static string Handle(JsonElement msg, out bool wait)
    {
        wait = false;
        switch (msg.GetProperty("type").GetString())
        {
            case "hello":
                return JsonSerializer.Serialize(new
                {
                    type = "hello",
                    protocol = Plugin.ProtocolVersion,
                    game_version = Application.version,
                    mod_version = Plugin.Version,
                    features = new[] { "body_positions", "spirit_msg", "frame", "light_radius", "dummy_actions", "meeting", "sabotage_info", "cooldowns", "reward_facts", "judge_overruled", "role_facts", "closed_doors", "cooldown_full" }, // what the environment's observation asks of the mod (env.py checks it)
                    map_size = 20.0, // provisional (the hello has no map yet): the environment measures the real size with the map_geometry operation (map bounds)
                    step_game_seconds = Rt.FixedUpdates * Time.fixedDeltaTime,
                    fixed_delta_time = Time.fixedDeltaTime,
                    time_scale = Rt.TimeScale,
                    pause_between_steps = Rt.Pause,
                    graphics = GraphicsInfo(), // how the game is running (window, no graphics...): read-only, so Python knows what the `pixels`/`ui` observation can expect
                });
            case "reset":
                // Not applied to the room (the room's own options decide): `seed`, `num_impostors`, `tasks_per_crew` (the environment warns when the room differs).
                SpiritFeed.Reset(); // the Spirit Guide message of the previous episode does not carry over to the new one
                DummyActs.Reset();
                DummyVitals.Reset();
                DummyJudge.Reset();
                MeetingInfo.Reset();
                RewardFacts.Reset();
                if (msg.TryGetProperty("config", out var cfg) && cfg.ValueKind == JsonValueKind.Object)
                {
                    // Run-time adjustments, without restarting the game. They change only `Rt` (never the file) and go back to the configuration when Python disconnects.
                    if (cfg.TryGetProperty("time_scale", out var ts)) Rt.TimeScale = ts.GetSingle();
                    if (cfg.TryGetProperty("uncap_frame_rate", out var uf)) Rt.Uncap = uf.GetBoolean();
                    if (cfg.TryGetProperty("mute_audio", out var ma)) Rt.MuteAudio = ma.GetBoolean();
                    if (cfg.TryGetProperty("skip_countdown", out var sc)) Rt.SkipCountdown = sc.GetBoolean();
                    if (cfg.TryGetProperty("exact_fast_steps", out var ef)) Rt.ExactFast = ef.GetBoolean();
                    if (cfg.TryGetProperty("fixed_updates_per_step", out var fu)) Rt.FixedUpdates = fu.GetInt32();
                    if (cfg.TryGetProperty("pause_between_steps", out var pb)) Rt.Pause = pb.GetBoolean();
                    if (cfg.TryGetProperty("num_dummies", out var nd) && nd.GetInt32() > 0) Dummies.Add(nd.GetInt32());
                    if (cfg.TryGetProperty("disable_game_end", out var dg)) Rt.DisableEnd = dg.GetBoolean();
                    if (cfg.TryGetProperty("human_ui", out var hu)) Rt.HumanUi = hu.GetBoolean();
                    if (cfg.TryGetProperty("auto_vote", out var av)) Rt.AutoVote = av.GetBoolean();
                    if (cfg.TryGetProperty("auto_proceed", out var ap)) Rt.AutoProceed = ap.GetBoolean();
                    if (cfg.TryGetProperty("auto_close_minigames", out var acm)) Rt.AutoCloseMinigames = acm.GetBoolean();
                    if (cfg.TryGetProperty("show_pointer", out var sp)) Rt.ShowPointer = sp.GetBoolean();
                    if (cfg.TryGetProperty("perf", out var pf)) { Perf.On = pf.GetBoolean(); Perf.Reset(); }
                    if (Rt.TimeScale == 1f) Time.timeScale = 1f;
                }
                StepCount = 0;
                Ticker.ResetReportPause();
                ChatLog.Clear();
                var resetPhase = CurrentPhase();
                bool episodeReset = msg.TryGetProperty("config", out var rc) && rc.ValueKind == JsonValueKind.Object && rc.TryGetProperty("num_players", out _);
                if (Rt.Pause && episodeReset && (resetPhase == "playing" || resetPhase == "meeting")) HoldAfterReset(); // the first step starts from exactly this state
                else _held = false;   // (a reset that only adjusts the speed, like the director's, never freezes the game)
                return StateJson();
            case "admin":
                return Admin(msg);
            case "step":
                // Applies the actions (local player and dummies) and replies only after N physics ticks (see OnFixedTick and Complete).
                ApplyActions(msg.GetProperty("actions"));
                wait = true;
                return "";
            default:
                return JsonSerializer.Serialize(new { type = "error", message = "unknown type" });
        }
    }

    // Operations that change the room or the world and need the game to RUN for Python to see the effect (see Ticker.Release). Queries are not here on purpose.
    internal static readonly HashSet<string> ReleasingOps = new()
    {
        "release", "host_local", "play_again", "start", "exit_to_menu", "set_map", "add_dummies", "tidy_lobby", "set_roles", "set_name",
        "set_option", "set_tasks", "complete_tasks", "teleport", "kill", "vote", "spirit_lab", "set_pet",
    };

    // "Match director" operations: create room, dummies, start, roles, leave. They reply immediately; Python waits for the phase.
    private static string Admin(JsonElement msg)
    {
        var log = Plugin.Instance.Log;
        var op = msg.GetProperty("op").GetString();
        if (op != null && ReleasingOps.Contains(op)) Ticker.Release();
        switch (op)
        {
            case "release": break;   // explicit: the match director's waits need the game running
            case "status": break;
            case "host_local": UiAuto.StartHostLocal(); break;
            case "play_again": UiAuto.StartPlayAgain(); break;
            case "tasks_report": return TasksReport();
            case "map_geometry": return Geo.Handle(msg);
            case "frame": return JsonSerializer.Serialize(FrameGrab.Handle(msg)); // the observation's `pixels` (amongus_v1 with pixels=...)
            case "get_options": // diagnostics: room options (read-only)
            {
                var o = GameOptionsManager.Instance?.CurrentGameOptions;
                var d = new Dictionary<string, object?>();
                foreach (var fname in new[] { "KillCooldown", "ViperDissolveTime", "TrackerDelay", "TrackerDuration", "TrackerCooldown", "PhantomCooldown", "PhantomDuration", "ShapeshifterCooldown", "ShapeshifterDuration",
                                          "GuardianAngelCooldown", "ProtectionDurationSeconds", "SpiritGuideCooldownSeconds", "CrewLightMod", "ImpostorLightMod", "NoisemakerAlertDuration" })
                    if (Enum.TryParse<AmongUs.GameOptions.FloatOptionNames>(fname, out var fn) && o != null) d[fname] = Try(() => o.GetFloat(fn));
                foreach (var iname in new[] { "DiscussionTime", "NumEmergencyMeetings", "EmergencyCooldown", "NumShortTasks", "NumLongTasks", "NumCommonTasks" })
                    if (Enum.TryParse<AmongUs.GameOptions.Int32OptionNames>(iname, out var inn) && o != null) d[iname] = Try(() => o.GetInt(inn));
                // What the game itself recommends for each number of players (index = players): the reference for whether a room is balanced.
                var rec = new
                {
                    kill_cooldown = Try(() => (int[])AmongUs.GameOptions.NormalGameOptionsV10.RecommendedKillCooldown), impostors = Try(() => (int[])AmongUs.GameOptions.NormalGameOptionsV10.RecommendedImpostors),
                    max_impostors = Try(() => (int[])AmongUs.GameOptions.NormalGameOptionsV10.MaxImpostors),
                };
                var emergencies = new Dictionary<string, object?>();
                foreach (var ep in PlayerControl.AllPlayerControls) if (ep != null) emergencies[$"player_{ep.PlayerId}"] = Try(() => ep.RemainingEmergencies);
                return JsonSerializer.Serialize(new { type = "get_options", options = d, anonymous_votes = MeetingInfo.Anonymous(), recommended = rec, emergencies_left = emergencies });
            }
            case "map_consoles": return JsonSerializer.Serialize(DummyActs.MapConsoles()); // diagnostics: the scene's map tables (admin)
            case "bodies_dump": return JsonSerializer.Serialize(DummyActs.Bodies()); // diagnostics
            case "complete_tasks": // LAB SHORTCUT (tests only): completes all of a player's tasks through the game's task RPC (e.g. to release the Judge, who is blocked until finishing them)
            {
                var cp = FindPlayer(msg.TryGetProperty("player", out var cw) ? cw.GetString() ?? "local" : "local");
                int doneN = 0;
                if (cp != null && cp.Data != null && cp.Data.Tasks != null)
                    foreach (var tk in cp.Data.Tasks) if (!tk.Complete) { cp.RpcCompleteTask(tk.Id); doneN++; }
                return JsonSerializer.Serialize(new { type = "complete_tasks", completed = doneN });
            }
            case "role_dump": { var rp = FindPlayer(msg.TryGetProperty("player", out var rw) ? rw.GetString() ?? "local" : "local"); return JsonSerializer.Serialize(rp == null ? new { error = "player not found" } : DummyActs.Dump(rp)); } // diagnostics
            case "set_option": // LAB SHORTCUT (tests only): changes a room option of this match (on/off, e.g. AnonymousVotes, or a number, e.g. KillCooldown) to test other rooms
            {
                var opts = GameOptionsManager.Instance?.currentNormalGameOptions;
                var oname = msg.GetProperty("name").GetString() ?? "";
                var val = msg.GetProperty("value");
                bool number = val.ValueKind == JsonValueKind.Number;
                if (opts != null && !number && Enum.TryParse<AmongUs.GameOptions.BoolOptionNames>(oname, out var bn)) opts.SetBool(bn, val.GetBoolean());
                else if (opts != null && number && Enum.TryParse<AmongUs.GameOptions.FloatOptionNames>(oname, out var fo)) opts.SetFloat(fo, val.GetSingle());
                else if (opts != null && number && Enum.TryParse<AmongUs.GameOptions.Int32OptionNames>(oname, out var io)) opts.SetInt(io, val.GetInt32());
                else return JsonSerializer.Serialize(new { type = "set_option", error = $"unknown option or no options: {oname}" });
                try { GameManager.Instance.LogicOptions.SetGameOptions(GameOptionsManager.Instance.CurrentGameOptions); } catch (Exception e) { log.LogWarning($"[lab] set_option: LogicOptions.SetGameOptions failed: {e.Message}"); }
                return JsonSerializer.Serialize(new { type = "set_option", name = oname, value = val, game_reads = MeetingInfo.Anonymous() });
            }
            case "sabotage_probe": return JsonSerializer.Serialize(SabotageRepair.Probe(msg)); // LAB DIAGNOSTIC: reads the sabotage systems and can send one raw system update (measures what repairs need)
            case "sabotage_log": return JsonSerializer.Serialize(new { type = "sabotage_log", calls = SabotageLog.Calls, timer = DummyActs.SabotageTimerValue() }); // diagnostics: what the game's sabotage map sends
            case "spirit_lab": return JsonSerializer.Serialize(SpiritLab.Handle(msg)); // LAB SHORTCUT: delivers a Spirit Guide message to the local player (tests)
            case "ui_dump": return UiDump();
            case "set_name": // only for demo RECORDINGS (the documentation's videos): changes a player's displayed name through the game's own RPC (does not touch the account or the saved settings)
            {
                var np = FindPlayer(msg.TryGetProperty("player", out var nw) ? nw.GetString() ?? "local" : "local");
                var nm = msg.GetProperty("name").GetString() ?? "";
                if (np != null && nm.Length > 0) np.RpcSetName(nm);
                break;
            }
            case "pets": return JsonSerializer.Serialize(Pets.List()); // the pets this account can wear (the game's list) and what each player wears
            case "set_pet": // equips a pet through the game's own RPC, only one the game lists as unlocked for this account (environment option `pets`; this match only)
                return JsonSerializer.Serialize(Pets.Set(FindPlayer(msg.TryGetProperty("player", out var pw) ? pw.GetString() ?? "local" : "local"), msg.TryGetProperty("pet", out var pn) ? pn.GetString() ?? "" : ""));
            case "trace_log": return JsonSerializer.Serialize(Trace.Handle(msg)); // diagnostics: game calls to role/meeting methods (read-only)
            case "assist_config": AssistTasks.Configure(msg.GetProperty("config")); break;
            case "teleport": Teleport(msg); break;
            case "set_tasks": SetTasks(msg); break;
            case "kill": LabKill(msg); break;
            case "demo_label": Rt.DemoLabel = msg.TryGetProperty("text", out var dl) ? dl.GetString() ?? "" : ""; break;
            case "screenshot": // DIAGNOSTICS (lab): saves the game screen as a PNG in BepInEx/amongus-rl/screenshots/ (only the file name of `path` is used: nothing is written elsewhere)
            {
                var name = System.IO.Path.GetFileName((msg.GetProperty("path").GetString() ?? "").Replace('\\', '/').Split('/')[^1]);
                if (string.IsNullOrWhiteSpace(name) || name.StartsWith(".")) return Server.ErrorReply("screenshot: give a file name");
                if (!name.EndsWith(".png", StringComparison.OrdinalIgnoreCase)) name += ".png";
                var dir = System.IO.Path.Combine(BepInEx.Paths.BepInExRootPath, "amongus-rl", "screenshots");
                System.IO.Directory.CreateDirectory(dir);
                var saved = System.IO.Path.Combine(dir, name);
                UnityEngine.ScreenCapture.CaptureScreenshot(saved);
                log.LogInfo($"[lab] screenshot: {saved}");
                return JsonSerializer.Serialize(new { type = "screenshot", path = saved });
            }
            case "vote": Vote(msg); break;
            case "set_map": SetMap(msg.GetProperty("map")); break;
            case "add_dummies": Dummies.Add(msg.TryGetProperty("n", out var n) ? n.GetInt32() : 6); break;
            case "in_wall": // diagnostics (read-only): who has the body INSIDE a wall or furniture (not just touching)
            {
                var stuck = new List<string>();
                foreach (var pc in PlayerControl.AllPlayerControls) if (pc != null && pc.Data != null && Ticker.BodyBlocked(pc.GetTruePosition(), 0.12f)) stuck.Add($"player_{pc.PlayerId}");
                return JsonSerializer.Serialize(new { type = "in_wall", players = stuck });
            }
            case "tidy_lobby": Dummies.Tidy(); break; // moves out of walls and furniture whoever the game put there (the dummies respawn at the lobby entry points, and some land on furniture)
            case "start": StartGame(); break;
            case "set_roles": SetRoles(msg.GetProperty("roles")); break;
            case "exit_to_menu":
                log.LogInfo("[admin] exit_to_menu");
                AmongUsClient.Instance?.ExitGame(DisconnectReasons.ExitGame);
                break;
            default: return JsonSerializer.Serialize(new { type = "error", message = $"unknown op: {op}" });
        }
        return StateJson();
    }

    /// <summary>Positions of the consoles the game associates with this player's task (`Console.FindTask`), when `Locations` fails.</summary>
    private static List<float[]> ConsolesOf(PlayerControl pc, PlayerTask task)
    {
        var list = new List<float[]>();
        try
        {
            var ship = ShipStatus.Instance;
            if (ship == null || ship.AllConsoles == null) return list;
            foreach (var c in ship.AllConsoles)
            {
                if (c == null) continue;
                var f = Try(() => c.FindTask(pc));
                if (f != null && f.Id == task.Id) list.Add(new[] { c.transform.position.x, c.transform.position.y });
            }
        }
        catch { }
        return list;
    }

    /// <summary>The room the task list shows for the task's current step. The game moves `StartAt` on after each step only for the local player (`UpdateArrowAndLocation`); a dummy's stayed at the first step's
    /// room, so for a dummy it is the room of the console the game itself associates with the task now, unless `StartAt` is already one of those.</summary>
    private static string? RoomOf(PlayerControl pc, PlayerTask task)
    {
        var listed = Try(() => task.StartAt.ToString());
        if (pc.AmOwner || Try(() => task.IsComplete)) return listed;
        string? next = null;
        var ship = ShipStatus.Instance;
        if (ship == null || ship.AllConsoles == null) return listed;
        foreach (var c in ship.AllConsoles)
        {
            if (c == null) continue;
            var f = Try(() => c.FindTask(pc));
            if (f == null || f.Id != task.Id) continue;
            var room = Try(() => c.Room.ToString());
            if (room == listed) return listed;
            next ??= room;
        }
        return next ?? listed;
    }

    // The number of a player's task in the map's list, from the player's data (-1 for what is not in it).
    // Only for real tasks: the lines of text in the list (a role's hint) and the repairs all have id 0, which is also a task's.
    private static int TaskTypeId(PlayerControl pc, PlayerTask t)
    {
        try
        {
            var data = pc.Data?.Tasks;
            if (data != null) foreach (var info in data) if (info.Id == t.Id) return info.TypeId;
        }
        catch { }
        return -1;
    }

    // Inventory for measuring (task assistance, stage A0): each player's tasks and the map's consoles. Read-only.
    private static string TasksReport()
    {
        var log = Plugin.Instance.Log;
        var tasks = new List<object>();
        int locErrors = 0;
        foreach (var pc in AllPlayers())
        {
            var list = pc.myTasks;
            if (list == null) continue;
            foreach (var t in list)
            {
                // Each property is read on its own: the game throws on some (e.g. Locations when it cannot find the task's console).
                var norm = Try(() => t.TryCast<NormalPlayerTask>());
                List<float[]>? locs = null;
                try
                {
                    var l = new List<float[]>();
                    if (t.Locations != null) foreach (var v in t.Locations) l.Add(new[] { v.x, v.y });
                    locs = l;
                }
                catch (Exception e)
                {
                    // Plan B: `Locations` throws for some steps (e.g. UploadData's upload). The task's console is what the game ITSELF points to through `Console.FindTask`.
                    var viaConsoles = ConsolesOf(pc, t);
                    if (viaConsoles.Count > 0) locs = viaConsoles;
                    locErrors++;
                    log.LogWarning($"[tasks] no positions: player_{pc.PlayerId} ({Try(() => pc.Data.RoleType.ToString())}, team {(Try(() => pc.Data.Role.IsImpostor) ? "impostor" : "crew")}) task {Try(() => t.TaskType.ToString())}: {e.Message.Split('\n')[0]}");
                }
                tasks.Add(new
                {
                    player = $"player_{pc.PlayerId}",
                    owner_role = Try(() => pc.Data.RoleType.ToString()),
                    owner_team = Try(() => pc.Data.Role.IsImpostor) ? "impostor" : "crew",
                    id = Try(() => (int)t.Id),
                    type_id = norm == null ? -1 : TaskTypeId(pc, t),   // which of the map's tasks it is (`set_tasks` takes it back)
                    type = Try(() => t.TaskType.ToString()),
                    room = RoomOf(pc, t),
                    has_location = Try(() => t.HasLocation),
                    step = Try(() => t.TaskStep),
                    length = Try(() => norm?.Length.ToString()),
                    max_step = Try(() => norm?.MaxStep),
                    locations = locs,
                    // Consoles the GAME associates with this task right now (`Console.FindTask`): these are the ones that really work. `Locations` may point to another console in the room (e.g. AlignEngineOutput's engine).
                    console_positions = ConsolesOf(pc, t),
                });
            }
        }
        var consoles = new List<object>();
        var ship = ShipStatus.Instance;
        if (ship != null && ship.AllConsoles != null)
        {
            foreach (var c in ship.AllConsoles)
            {
                var kinds = new List<string>();
                try { if (c.TaskTypes != null) foreach (var k in c.TaskTypes) kinds.Add(k.ToString()); } catch { }
                var pos = Try(() => c.transform.position);
                consoles.Add(new
                {
                    id = Try(() => (int)c.ConsoleId),
                    room = Try(() => c.Room.ToString()),
                    usable_distance = Try(() => c.usableDistance),
                    only_from_below = Try(() => c.onlyFromBelow),   // only used with the player below the console (smaller y)
                    check_walls = Try(() => c.checkWalls),          // not used through a wall (line of sight on the Ship layer)
                    pos = new[] { pos.x, pos.y },
                    task_types = kinds,
                });
            }
        }
        // System consoles (emergency button, admin, cameras, vitals...): position and use distance.
        var systemConsoles = new List<object>();
        try
        {
            foreach (var sc in UnityEngine.Object.FindObjectsOfType<SystemConsole>())
            {
                if (sc == null) continue;
                var p = sc.transform.position;
                systemConsoles.Add(new { name = sc.gameObject.name, pos = new[] { p.x, p.y }, usable_distance = Try(() => sc.usableDistance), freeplay_only = Try(() => sc.FreeplayOnly) });
            }
        }
        catch (Exception e) { log.LogWarning($"[tasks] system consoles: {e.Message}"); }
        var vents = new List<object>();
        try
        {
            if (ship != null && ship.AllVents != null)
                foreach (var v in ship.AllVents)
                    vents.Add(new { id = v.Id, pos = new[] { v.transform.position.x, v.transform.position.y },
                                    left = v.Left != null ? (int?)v.Left.Id : null, center = v.Center != null ? (int?)v.Center.Id : null, right = v.Right != null ? (int?)v.Right.Id : null });
        }
        catch (Exception e) { log.LogWarning($"[tasks] vents: {e.Message}"); }
        // Tasks that exist on the map (index used by set_tasks), with category and number of steps.
        var mapTasks = new List<object>();
        try
        {
            if (ship != null)
            {
                var all = ship.GetAllTasks();
                for (int i = 0; i < all.Count; i++)
                {
                    var nt = Try(() => all[i].TryCast<NormalPlayerTask>());
                    mapTasks.Add(new { index = i, type = Try(() => all[i].TaskType.ToString()), length = Try(() => nt?.Length.ToString()), max_step = Try(() => nt?.MaxStep) });
                }
            }
        }
        catch (Exception e) { log.LogWarning($"[tasks] map list: {e.Message}"); }
        var opts = GameOptionsManager.Instance?.currentNormalGameOptions;
        return JsonSerializer.Serialize(new
        {
            type = "tasks_report",
            map_tasks = mapTasks,
            system_consoles = systemConsoles,
            vents,
            phase = CurrentPhase(),
            map = ship != null ? Try(() => ship.Type.ToString()) : null,
            map_id = opts != null ? (int?)opts.MapId : null,
            common_tasks = Try(() => opts?.NumCommonTasks), short_tasks = Try(() => opts?.NumShortTasks), long_tasks = Try(() => opts?.NumLongTasks),
            location_errors = locErrors,
            tasks,
            consoles,
        });
    }

    // UI diagnostics (and prototype of the `ui` observation): buttons active on screen. Read-only.
    private static string UiDump()
    {
        var mm = UnityEngine.Object.FindObjectOfType<MainMenuManager>();
        var host = UnityEngine.Object.FindObjectOfType<HostLocalGameButton>();
        var buttons = new List<object>();
        try
        {
            foreach (var b in UnityEngine.Object.FindObjectsOfType<PassiveButton>())
            {
                if (b == null || !b.isActiveAndEnabled) continue;
                var pos = b.transform.position;
                var parent = b.transform.parent != null ? b.transform.parent.name : "";
                buttons.Add(new { name = b.gameObject.name, parent, pos = new[] { pos.x, pos.y }, screen = UiInfo.Rect(b) });
            }
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[ui] {e.Message}"); }
        return JsonSerializer.Serialize(new
        {
            type = "ui_dump",
            phase = CurrentPhase(),
            main_menu = mm != null,
            loading_overlay = Try(() => GameObject.Find("AccountManager/BackgroundFill/BlockFill") != null), // the game's "Loading" screen is still up: its solid collider pushes players out of the map; only create the room after it is gone
            play_local_exists = mm != null && mm.playLocalButton != null,
            play_local_active = mm != null && mm.playLocalButton != null && mm.playLocalButton.isActiveAndEnabled,
            play_active = mm != null && mm.playButton != null && mm.playButton.isActiveAndEnabled,
            host_local_button_active = host != null && host.isActiveAndEnabled,
            host_buttons = HostButtonsInfo(),
            minigame_open = Minigame.Instance != null,
            minigame = UiInfo.Minigame_(),
            oracle = Oracle.ForOpenMinigame(),
            role_state = Oracle.LocalRoleState(),
            card = UiInfo.CardDiag(),
            garbage = UiInfo.GarbageDiag(),
            meeting = UiInfo.Meeting(),
            pointer = new { active = VMouse.Active, x = VMouse.Norm.x, y = VMouse.Norm.y, pbm = UiInfo.ButtonManager() },
            clock = new { frame = Time.frameCount, unscaled = Time.unscaledTime, target_fps = Application.targetFrameRate, vsync = QualitySettings.vSyncCount },
            map = Acts.MapInfo(),
            screen = new[] { Screen.width, Screen.height },
            buttons,
        });
    }

    private static List<object> HostButtonsInfo()
    {
        var l = new List<object>();
        try { foreach (var b in UnityEngine.Object.FindObjectsOfType<HostLocalGameButton>()) l.Add(new { name = b.gameObject.name, active = b.isActiveAndEnabled, mode = b.NetworkMode.ToString() }); } catch { }
        return l;
    }

    /// <summary>Game execution mode, read from Unity itself (diagnostics; changes nothing).</summary>
    internal static object GraphicsInfo() => new
    {
        batch_mode = Try(() => Application.isBatchMode),
        device = Try(() => SystemInfo.graphicsDeviceType.ToString()),
        width = Try(() => Screen.width), height = Try(() => Screen.height),
        fullscreen = Try(() => Screen.fullScreen),
        quality = Try(() => QualitySettings.GetQualityLevel()),
        target_fps = Try(() => Application.targetFrameRate),
        args = Try(() => string.Join(" ", Environment.GetCommandLineArgs())),
        cameras = Try(() => Camera.allCamerasCount),
    };

    private static T? Try<T>(Func<T> f)
    {
        try { return f(); } catch { return default; }
    }

    // Picks the room's map (a host option, as in the lobby menu). Use in the lobby, before starting.
    private static void SetMap(JsonElement v)
    {
        var log = Plugin.Instance.Log;
        var o = GameOptionsManager.Instance?.currentNormalGameOptions;
        if (o == null) { log.LogWarning("[admin] set_map: no game options (not in the lobby?)"); return; }
        byte id = v.ValueKind == JsonValueKind.Number ? (byte)v.GetInt32() : (byte)(int)Enum.Parse<MapNames>(v.GetString()!, true);
        o.MapId = id;
        log.LogInfo($"[admin] set_map: MapId = {id} ({(MapNames)id})");
    }

    // The `vote` admin operation (assisted levels): the agent picks who to vote for (or "skip"); the mod uses the game's own vote command (CastVote).
    // The voting and voter checks come first (CastVote repeats them), so a request without `target` only fails when there is someone who could vote.
    private static void Vote(JsonElement msg)
    {
        var log = Plugin.Instance.Log;
        var m = MeetingHud.Instance;
        if (m == null || (m.state != MeetingHud.MeetingStates.NotVoted && m.state != MeetingHud.MeetingStates.Voted))
        { log.LogWarning("[assist] vote: no voting open"); return; }
        var voter = FindPlayer(msg.TryGetProperty("player", out var who) ? who.GetString() ?? "local" : "local");
        if (voter == null || voter.Data == null || voter.Data.IsDead || !Controllable(voter)) { log.LogWarning("[assist] vote: invalid voter (dead or not controllable)"); return; }
        CastVote(voter, msg.GetProperty("target").GetString() ?? "skip");
    }

    // LAB SHORTCUT (tests only): kills a player through the game's own kill RPC (the game assigns the ghost role).
    // It serves to test the ghost roles without staging a real kill. `by` (optional) is the killer; default: the player itself.
    private static void LabKill(JsonElement msg)
    {
        var log = Plugin.Instance.Log;
        var victim = FindPlayer(msg.TryGetProperty("player", out var who) ? who.GetString() ?? "local" : "local");
        var killer = msg.TryGetProperty("by", out var by) ? FindPlayer(by.GetString() ?? "") : victim;
        if (victim == null || killer == null || victim.Data == null || victim.Data.IsDead) { log.LogWarning("[lab] kill: invalid or already dead player"); return; }
        killer.RpcMurderPlayer(victim, true);
        log.LogInfo($"[lab] kill: player_{victim.PlayerId} eliminated by player_{killer.PlayerId}");
    }

    // LAB SHORTCUT (tests only): gives the player exactly these tasks (type names; "Type#k" = the k-th instance of the type),
    // through the game's own task RPC. It serves to test each minigame without depending on the random draw. It also replies with the map's task list.
    private static void SetTasks(JsonElement msg)
    {
        var log = Plugin.Instance.Log;
        var pc = FindPlayer(msg.TryGetProperty("player", out var who) ? who.GetString() ?? "local" : "local");
        var ship = ShipStatus.Instance;
        if (pc == null || pc.Data == null || ship == null) { log.LogWarning("[lab] set_tasks: no player or no ship"); return; }
        var all = ship.GetAllTasks();
        var names = new List<string>();
        for (int i = 0; i < all.Count; i++) names.Add(all[i].TaskType.ToString());
        if (!msg.TryGetProperty("types", out var types)) return; // list only
        var ids = new List<byte>();
        foreach (var e in types.EnumerateArray())
        {
            if (e.ValueKind == JsonValueKind.Number)   // the task's own number on this map, as `tasks_report` gives it (`type_id`): repeats exactly the tasks of an earlier draw
            {
                if (e.TryGetInt32(out var tid) && tid >= 0 && tid < all.Count) ids.Add((byte)tid);
                else log.LogWarning($"[lab] set_tasks: this map has no task number {e.GetRawText()}");
                continue;
            }
            var spec = e.GetString() ?? "";
            int k = 0;
            var hash = spec.IndexOf('#');
            if (hash >= 0) { int.TryParse(spec.AsSpan(hash + 1), out k); spec = spec.Substring(0, hash); }
            int seen = 0, found = -1;
            for (int i = 0; i < names.Count; i++) if (names[i] == spec && seen++ == k) { found = i; break; }
            if (found < 0) { log.LogWarning($"[lab] set_tasks: type '{spec}' (#{k}) does not exist on this map"); continue; }
            ids.Add((byte)found);
        }
        pc.Data.RpcSetTasks(new Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<byte>(ids.ToArray()));
        log.LogInfo($"[lab] set_tasks: player_{pc.PlayerId} -> {string.Join(",", ids)}");
    }

    /// <summary>Does the player's body hit something solid at this point? Uses the SAME collision mask the game uses for the player to walk (`Constants.ShipAndObjectsMask`: walls and objects).</summary>
    internal static bool BodyBlocked(Vector2 truePos, float radius = 0.19f)
    {
        var triggers = Physics2D.queriesHitTriggers;
        Physics2D.queriesHitTriggers = false; // zones (triggers, like the whole lobby room) block nobody
        try { return Physics2D.OverlapCircle(truePos, radius, Constants.ShipAndObjectsMask) != null; }
        finally { Physics2D.queriesHitTriggers = triggers; }
    }

    /// <summary>Is there a free straight path (for the body) from `from` to `to`? It is used to place someone only where the source player could walk in a straight line (and not behind a wall).</summary>
    internal static bool StraightClear(Vector2 from, Vector2 to)
    {
        var d = to - from;
        var len = d.magnitude;
        if (len < 0.01f) return true;
        var triggers = Physics2D.queriesHitTriggers;
        Physics2D.queriesHitTriggers = false;
        try { return Physics2D.CircleCast(from, 0.1f, d / len, len, Constants.ShipAndObjectsMask).collider == null; }
        finally { Physics2D.queriesHitTriggers = triggers; }
    }

    /// <summary>The free point nearest to `want` (BODY position, the same one the state reports); with `reachFrom`, also reachable in a straight line from it. If `want` already works, returns it; otherwise searches in rings of 0.1 up to 3 units.</summary>
    internal static Vector2 FreeSpot(Vector2 want, Vector2? reachFrom = null)
    {
        Physics2D.SyncTransforms(); // newly created objects (the lobby has just loaded) only enter collision queries after being synchronised
        for (int pass = 0; pass < (reachFrom == null ? 1 : 2); pass++) // 2nd pass without the straight-path requirement (source player pressed against a wall)
        {
            bool ok(Vector2 p) => !BodyBlocked(p) && (pass == 1 || reachFrom == null || StraightClear(reachFrom.Value, p));
            if (ok(want)) return want;
            for (float r = 0.1f; r <= 3f; r += 0.1f)
                for (int k = 0; k < 16; k++)
                {
                    var a = k * Mathf.PI / 8f;
                    var p = want + new Vector2(Mathf.Cos(a), Mathf.Sin(a)) * r;
                    if (ok(p)) return p;
                }
        }
        return want;
    }

    /// <summary>Places the player's BODY at `truePos` (or at the nearest free point): `SnapTo` takes the transform position, which sits 0.36 above the body; without compensating, the body fell into a wall.</summary>
    internal static Vector2 PlaceBody(PlayerControl pc, Vector2 truePos, Vector2? reachFrom = null)
    {
        var spot = FreeSpot(truePos, reachFrom);
        var offset = (Vector2)pc.transform.position - pc.GetTruePosition();
        pc.NetTransform.SnapTo(spot + offset);
        return spot;
    }

    // LAB SHORTCUT (tests only): puts a player at a position. It is not part of the agent's action space.
    private static void Teleport(JsonElement msg)
    {
        var log = Plugin.Instance.Log;
        var pc = FindPlayer(msg.TryGetProperty("player", out var who) ? who.GetString() ?? "local" : "local");
        if (pc == null) { log.LogWarning("[lab] teleport: player not found"); return; }
        var arr = msg.GetProperty("pos");
        var want = new Vector2(arr[0].GetSingle(), arr[1].GetSingle());
        var spot = PlaceBody(pc, want); // `pos` is the body position (the state's); if it is in a wall or furniture, it goes to the nearest free point
        log.LogInfo($"[lab] teleport: player_{pc.PlayerId} -> ({spot.x:F1}, {spot.y:F1})" + (spot != want ? $" (requested ({want.x:F1}, {want.y:F1}) was blocked)" : ""));
    }

    private static void StartGame()
    {
        var gsm = GameStartManager.Instance;
        if (gsm == null) { Plugin.Instance.Log.LogWarning("[admin] start: GameStartManager missing (not in the lobby?)"); return; }
        gsm.BeginGame();                // equivalent to pressing "Start": the countdown begins
        if (Rt.SkipCountdown) gsm.countDownTimer = 0.5f; // by default the normal countdown (5 s) runs
        Plugin.Instance.Log.LogInfo("[admin] start: BeginGame()");
    }

    private static void SetRoles(JsonElement roles)
    {
        var log = Plugin.Instance.Log;
        foreach (var kv in roles.EnumerateObject())
        {
            var pc = FindPlayer(kv.Name);
            if (pc == null) { log.LogWarning($"[admin] set_roles: {kv.Name} does not exist"); continue; }
            if (!Enum.TryParse<AmongUs.GameOptions.RoleTypes>(kv.Value.GetString(), out var role))
            { log.LogWarning($"[admin] set_roles: unknown role {kv.Value.GetString()}"); continue; }
            pc.RpcSetRole(role, true); // true = overrides the already assigned role (lab shortcut)
            // The local player already has the role assigned and the RPC does not change it: also use the game's own role setter (local effect).
            if ((pc.AmOwner || pc.isDummy) && RoleManager.Instance != null) // includes the dummies: the RPC alone does not change the role of someone who already has one
            {
                try { RoleManager.Instance.SetRole(pc, role); }
                catch (Exception e) { log.LogWarning($"[admin] set_roles: RoleManager.SetRole failed: {e.Message}"); }
            }
            log.LogInfo($"[admin] set_roles: {kv.Name} -> {role} (role now: {Try(() => pc.Data.RoleType.ToString())})");
        }
    }

    // Voting in a meeting (used by the `vote` operation and by the semantic `target` choice of the assisted levels): the game's own vote command.
    internal static void CastVote(PlayerControl voter, string t)
    {
        var log = Plugin.Instance.Log;
        var m = MeetingHud.Instance;
        if (m == null || (m.state != MeetingHud.MeetingStates.NotVoted && m.state != MeetingHud.MeetingStates.Voted))
        { log.LogWarning("[assist] vote: no voting open"); return; }
        if (voter.Data == null || voter.Data.IsDead || !Controllable(voter)) { log.LogWarning("[assist] vote: invalid voter (dead or not controllable)"); return; }
        byte target;
        if (t == "skip") target = (byte)PlayerVoteArea.SkippedVote;
        else
        {
            var tp = FindPlayer(t);
            if (tp == null || tp.Data == null || tp.Data.IsDead) { log.LogWarning($"[assist] vote: invalid target {t}"); return; }
            target = tp.PlayerId;
        }
        m.CmdCastVote(voter.PlayerId, target);
        log.LogInfo($"[assist] vote: player_{voter.PlayerId} -> {t}");
    }

    /// <summary>Judge: can they overrule a vote now? Only the game's own predicates (`JudgeRole`): tasks done, still has uses, has not overruled in this meeting, voting open and communications working.</summary>
    internal static bool JudgeCanOverrule(PlayerControl pc)
    {
        var m = MeetingHud.Instance;
        if (m == null || pc.Data == null || pc.Data.IsDead || (m.state != MeetingHud.MeetingStates.NotVoted && m.state != MeetingHud.MeetingStates.Voted)) return false;
        var jr = Try(() => pc.Data.Role?.TryCast<JudgeRole>());
        if (jr == null) return false;
        if (Try(() => jr.IsBlockedByTasks()) || !Try(() => jr.HasAnOverruleUse) || Try(() => jr.HasAlreadyOverruledThisMeeting)) return false;
        foreach (var a in m.playerStates) if (a != null && Try(() => a.JudgeOverruleButtonCommsDisable != null && a.JudgeOverruleButtonCommsDisable.activeInHierarchy)) return false; // communications sabotaged (the local player's meeting screen)
        if (DummyVitals.CommsSabotaged()) return false; // communications sabotaged (the game's system: what disables the button on every client)
        return true;
    }

    /// <summary>Overrules a player's vote through the same method the game's button calls (`JudgeRole.TryOverrule`), for the assisted levels; a dummy Judge through the host's path (`DummyJudge`).</summary>
    internal static bool Overrule(PlayerControl judge, string t)
    {
        var log = Plugin.Instance.Log;
        if (!JudgeCanOverrule(judge)) { log.LogWarning("[assist] overrule: the game does not allow it now (tasks, uses, meeting or communications)"); return false; }
        var tp = FindPlayer(t);
        if (tp == null || tp.Data == null || tp.Data.IsDead) { log.LogWarning($"[assist] overrule: invalid target {t}"); return false; }
        var jr = judge.Data.Role.TryCast<JudgeRole>()!;
        bool ok;
        PlayerVoteArea? area = null;
        foreach (var a in MeetingHud.Instance!.playerStates) if (a != null && a.PlayerId == tp.PlayerId) { area = a; break; }
        if (judge.AmOwner && !judge.isDummy && area != null)
        {
            area.JudgeOverruleVote(); // the same method the game's button calls (enqueues, applies and consumes the use)
            ok = Try(() => jr.HasAlreadyOverruledThisMeeting);
        }
        else if (judge.isDummy) ok = DummyJudge.Overrule(judge, tp); // the game's own TryOverrule refuses a dummy; the host's path for the request accepts it (RoleViews.cs)
        else ok = jr.TryOverrule(tp.PlayerId);
        log.LogInfo($"[assist] overrule: player_{judge.PlayerId} -> {t} ({(ok ? "accepted" : "refused by the game")})");
        return ok;
    }

    private static List<float[]> BodyPositions(List<DeadBody> bodies)
    {
        var l = new List<float[]>();
        foreach (var b in bodies) { var p = b.transform.position; l.Add(new[] { p.x, p.y }); }
        return l;
    }

    // Which room each door slot (door_0...) represents on this map.
    private static List<object> DoorSlots()
    {
        var slots = new List<object>();
        var rooms = Acts.DoorRooms();
        for (int i = 0; i < rooms.Count && i < 16; i++) slots.Add(new { slot = $"door_{i}", room = rooms[i].ToString() });
        return slots;
    }

    // Format defined in src/amongus_rl/protocol.py (State / Player).
    private static string StateJson()
    {
        var players = new List<object>();
        var tBodies = Perf.Now();
        // Bodies only exist if someone died: with no dead, skip the scene search at every step (~1.4 ms).
        bool anyDead = false;
        foreach (var q in AllPlayers()) if (q.Data != null && q.Data.IsDead) { anyDead = true; break; }
        var bodies = anyDead ? FindBodies() : new List<DeadBody>();
        Perf.AddBodies(tBodies);
        foreach (var pc in AllPlayers())
        {
            var pos = pc.GetTruePosition();
            var info = pc.Data;
            int done = 0, total = 0;
            if (info != null && info.Tasks != null)
            {
                total = info.Tasks.Count;
                foreach (var t in info.Tasks) if (t.Complete) done++;
            }
            players.Add(new
            {
                id = $"player_{pc.PlayerId}",
                local = PlayerControl.LocalPlayer != null && pc.PlayerId == PlayerControl.LocalPlayer.PlayerId,
                owned = pc.AmOwner, // this client owns the object (also true for the dummies, e.g. Freeplay)
                dummy = pc.isDummy,
                can_move = (pc.isDummy && !pc.AmOwner ? DummyMove.CanMove(pc) : pc.CanMove) && !(pc.isDummy && (NpcTasks.Busy(pc.PlayerId) || DummyVitals.IsOpen(pc))), // dummy on a task or with its vitals open: standing still, like the local player inside a minigame
                pos = new[] { pos.x, pos.y },
                alive = !info.IsDead,
                role = info.Role != null && info.Role.IsImpostor ? "impostor" : "crew",
                role_type = info.RoleType.ToString(), // the game's exact role (Crewmate, Scientist, Judge, Impostor...)
                net_id = pc.NetId,                    // the object's network id (unique per object)
                tasks_done = done,
                tasks_total = total,
                in_vent = Try(() => pc.inVent),
                cooldowns = Cooldowns.For(pc), // seconds left until kill, ability, ability 2 and sabotage
                cooldown_full = Cooldowns.Full(pc), // the full duration of each one (room options; 0 = unknown)
                light_radius = Try(() => ShipStatus.Instance.CalculateLightRadius(pc.Data)), // the player's vision radius, computed by the game (role, lights, room options)
                tracking = Try(() => pc.isTrackingPlayer),
                visible = Try(() => pc.Visible),
                invisible = Try(() => pc.shouldAppearInvisible) || Try(() => pc.PhantomFadeActive),
                protected_by_guardian = Try(() => pc.protectedByGuardianId) >= 0,
                protected_by = Try(() => pc.protectedByGuardianId) is int gid && gid >= 0 ? gid : -1, // the Guardian Angel's id (hidden information: rewards and debug only)
                overruled = Try(() => info.Role != null && info.Role.TryCast<JudgeRole>() is JudgeRole jr && jr.HasAlreadyOverruledThisMeeting), // a Judge overruled a vote in this meeting (the game's role field; hidden: rewards and debug only)
                shifted_as = Try(() => pc.shapeshiftTargetPlayerId) is int sid && sid >= 0 && Try(() => pc.shapeshifting) ? $"player_{sid}" : null,
                spirit_msg = SpiritFeed.For(pc), // Spirit Guide images received (only the local player has a HUD to receive them)
                minimap = MapOverlay.For(pc),    // the game's map while the player has it open: "you are here" and the task icons (only the local player has a HUD map)
                vitals = DummyVitals.For(pc),    // Scientist: what its open vitals show (null = closed; empty = communications sabotaged)
                has_pet = Pets.HasPet(pc),       // the player wears a pet (cosmetic)
                petting = Pets.Petting(pc),      // the player is petting its pet now
                can = PlayerControl.LocalPlayer != null && pc.PlayerId == PlayerControl.LocalPlayer.PlayerId ? Acts.LocalCan(pc) : DummyCan(pc, bodies),
            });
        }
        return JsonSerializer.Serialize(new
        {
            type = "state",
            tick = StepCount, // environment steps since the 'reset' (Python compares it with max_cycles)
            game_time = Time.fixedTime,                                        // the game's physics clock (s): Python measures how much game time each step took
            step_seconds = Math.Max(1, Rt.FixedUpdates) * Time.fixedDeltaTime,  // game time a step is meant to take
            realtime = !Rt.Pause,                                            // true: the game does not wait for Python between steps
            time_scale = Rt.TimeScale,                                       // game speed requested (1 = normal); how a fast step stays N ticks long: ApplyCapture, ApplyTimeScale
            phase = CurrentPhase(),
            network_mode = AmongUsClient.Instance != null ? AmongUsClient.Instance.NetworkMode.ToString() : null,
            assist = AssistTasks.Level,
            meeting_state = MeetingHud.Instance != null ? MeetingHud.Instance.state.ToString() : null,
            winner = EndGamePatch.Winner,
            end_reason = EndGamePatch.Reason,
            players,
            chat = ChatLog.Recent(),
            sabotage_doors = DoorSlots(),
            sabotage_active = Acts.SabotageActive(),
            doors_closed = Acts.DoorsClosed(),
            bodies = bodies.Count,
            body_positions = BodyPositions(bodies), // where the bodies are (the observation only uses those the player sees)
            meeting = MeetingInfo.Current(),         // meeting: state, who voted, vote count, ejected (what the game shows)
            sabotage_info = SabotageInfo.Info(),     // active sabotage, countdown, system cooldown, closed doors and who started it
            // Hidden information for the rewards and the debug mode only (RewardFacts.cs); the environment never puts it in an observation:
            kills = RewardFacts.Kills(),              // this episode's kills: {killer, victim, tick, time}
            failed_kills = RewardFacts.FailedKills(), // kills a Guardian Angel's protection blocked: {killer, victim, protected_by, tick, time}
            interrogations = RewardFacts.Interrogations(),   // the Detective's interrogations: {detective, suspect, tick, time}
            spirit_messages = RewardFacts.SpiritMessages(),  // the Spirit Guide's messages: {sender, target, tick, time}
            dissolves = RewardFacts.Dissolves(),             // the Viper's victims whose bodies dissolved unreported: {viper, victim, tick, time}
            noisemaker_alerts = RewardFacts.NoisemakerAlerts(), // the Noisemaker's death alerts: {noisemaker, tick, time}
            room_options = RewardFacts.RoomOptions(), // {task_bar_mode, confirm_ejects}: what the room tells the players
            ui = VMouse.UiOpen() ? UiInfo.Elements() : new List<object>(),
        });
    }
}

/// <summary>
/// `MinPlayers` option (0 = off, the default): lowers the host's minimum player count so small matches can start
/// on the private server. Local effect; it does not change the server or the other clients.
/// </summary>
[HarmonyPatch(typeof(GameStartManager), nameof(GameStartManager.Update))]
internal static class MinPlayersPatch
{
    private static bool _logged;

    public static void Prefix(GameStartManager __instance)
    {
        if (!_logged)
        {
            Plugin.Instance.Log.LogInfo($"[test 1] original MinPlayers = {__instance.MinPlayers}");
            _logged = true;
        }
        if (Safety.Allowed && Plugin.MinPlayersOverride.Value > 0) __instance.MinPlayers = Plugin.MinPlayersOverride.Value;
    }
}

/// <summary>Movement command per player (PlayerId), coming from Python; valid for 1 s without a new 'step'.</summary>
internal static class Control
{
    private static readonly Dictionary<byte, (Vector2 move, float expires)> Moves = new();

    public static void Set(byte playerId, Vector2 move) => Moves[playerId] = (move, Time.unscaledTime + 1f);

    public static bool TryGet(byte playerId, out Vector2 move)
    {
        if (Moves.TryGetValue(playerId, out var m) && Time.unscaledTime < m.expires) { move = m.move; return true; }
        move = Vector2.zero;
        return false;
    }
}

/// <summary>
/// Whether a dummy (a player with no client of its own) can walk. The game's `PlayerControl.CanMove` mixes per-player state with state of THIS client's screen (a minigame, the chat or the map open on
/// the local player), which in a real match only the owner's client sees. For a dummy that made every bot freeze while the local player was inside a minigame. A dummy can walk when its own player can
/// (`moveable`) and no match-wide scene stops everybody: a meeting, the ejection scene or the introduction.
/// </summary>
internal static class DummyMove
{
    internal static bool CanMove(PlayerControl pc)
    {
        try
        {
            return pc.moveable && MeetingHud.Instance == null && ExileController.Instance == null && IntroCutscene.Instance == null;
        }
        catch { return false; }
    }
}

/// <summary>
/// The same answer for the game's own rules: `Console.CanUse`, `Vent.CanUse` and `SystemConsole.CanUse` ask `PlayerControl.CanMove`, so a dummy could not start a task, enter a vent or repair while the
/// local player had a minigame open. Only dummies are affected; the local player keeps the game's answer.
/// </summary>
[HarmonyPatch(typeof(PlayerControl), nameof(PlayerControl.CanMove), MethodType.Getter)]
internal static class DummyCanMovePatch
{
    public static void Postfix(PlayerControl __instance, ref bool __result)
    {
        if (__instance.isDummy && !__instance.AmOwner && Safety.Allowed) __result = DummyMove.CanMove(__instance);
    }
}

[HarmonyPatch(typeof(PlayerPhysics), nameof(PlayerPhysics.FixedUpdate))]
internal static class MovePatch
{
    public static void Postfix(PlayerPhysics __instance)
    {
        if (!Safety.Allowed) return; // lock: does not touch players outside a local/private server
        var pc = __instance.myPlayer;
        if (pc == null) return;
        bool controllable = pc.AmOwner || pc.isDummy;
        var local = PlayerControl.LocalPlayer;
        bool isLocal = local != null && pc.PlayerId == local.PlayerId;

        if (Ticker.Held) // the step has already finished: nobody walks in the ticks left in the same frame
        {
            if (controllable) __instance.SetNormalizedVelocity(Vector2.zero);
            return;
        }
        if (controllable && (pc.isDummy && !pc.AmOwner ? DummyMove.CanMove(pc) : pc.CanMove) && Control.TryGet(pc.PlayerId, out var mv))
            __instance.SetNormalizedVelocity(pc.isDummy && (NpcTasks.Busy(pc.PlayerId) || DummyVitals.IsOpen(pc)) ? Vector2.zero : mv); // dummy busy on a task or with its vitals open stands still
        if (pc.isDummy && !pc.AmOwner && pc.killTimer > 0f && MeetingHud.Instance == null) pc.killTimer = Mathf.Max(0f, pc.killTimer - Time.fixedDeltaTime); // does not run during a meeting
        if (isLocal) AssistTasks.OnFixedTick(); // assisted tasks: game time, not real time
        if (isLocal) NpcTasks.OnFixedTick();    // the dummies' tasks (one tick at a time)
        if (isLocal) DummyVitals.OnFixedTick(); // the dummies' vitals battery (game time)
        if (isLocal) Acts.OnFixedTick();         // chosen sabotage: waits for the map to open (game time)
        if (isLocal) Ticker.OnFixedTick(); // counts the step's game time (even if the player cannot move)
    }
}

/// <summary>
/// Leave penalty (ban points): the game stores this locally (PlayerBanData) and applies it to whoever leaves in the middle
/// of a match. In our lab matches (DisableGameEnd) every exit counts as leaving. That is why the mod
/// ignores the penalty, but ONLY when the selected server is local (127.0.0.1): on official servers nothing changes.
/// </summary>
internal static class LocalServer
{
    public static bool Active()
    {
        try
        {
            var hosts = Safety.RegionHostsPublic();   // the ping server AND every game server of the region must be this computer
            if (hosts.Count == 0) return false;
            foreach (var h in hosts) if (!(h == "localhost" || h == "::1" || h == "[::1]" || (IPAddress.TryParse(h, out var ip) && IPAddress.IsLoopback(ip)))) return false;
            return true;
        }
        catch { return false; } // when in doubt, touch nothing
    }
}

[HarmonyPatch(typeof(AmongUs.Data.Player.PlayerBanData), nameof(AmongUs.Data.Player.PlayerBanData.IsBanned), MethodType.Getter)]
internal static class IsBannedPatch
{
    public static bool Prefix(ref bool __result)
    {
        if (!Plugin.IgnoreBan.Value || !LocalServer.Active()) return true; // off, official server or other: original behaviour
        __result = false;
        return false;
    }
}

[HarmonyPatch(typeof(AmongUs.Data.Player.PlayerBanData), nameof(AmongUs.Data.Player.PlayerBanData.BanPoints), MethodType.Setter)]
internal static class BanPointsPatch
{
    // On the local server the points do not increase; the game may still lower them (its own decay).
    public static bool Prefix(AmongUs.Data.Player.PlayerBanData __instance, float value)
    {
        if (!Plugin.IgnoreBan.Value || !LocalServer.Active()) return true;
        try { return value <= __instance.BanPoints; } catch { return true; }
    }
}

/// <summary>
/// Creates dummy players (isDummy) in the room, copying what the game does in Practice/Freeplay.
/// It only makes sense as host, preferably in the lobby (before starting), so the game assigns roles and tasks to them.
/// EXPERIMENTAL: the game's exact sequence is not public (interop only shows names); adjust according to the tests.
/// </summary>
internal static class Dummies
{
    /// <summary>Moves to the nearest free point (by the game's colliders) the players whose body is inside a wall or furniture. It only moves those that are blocked; it changes no rule.</summary>
    internal static void Tidy()
    {
        var log = Plugin.Instance.Log;
        int moved = 0;
        foreach (var pc in PlayerControl.AllPlayerControls)
        {
            if (pc == null || pc.Data == null) continue;
            var pos = pc.GetTruePosition();
            if (!Ticker.BodyBlocked(pos, 0.12f)) continue;
            var spot = Ticker.PlaceBody(pc, pos, null);
            moved++;
            log.LogInfo($"[dummies] tidied player_{pc.PlayerId}: ({pos.x:F2}, {pos.y:F2}) was inside a wall/furniture -> ({spot.x:F2}, {spot.y:F2})");
        }
        if (moved > 0) log.LogInfo($"[dummies] {moved} player(s) moved out of walls/furniture");
    }

    public static int Created; // how many dummies the mod has created in this session

    // The game does not run the kill timer of a player without an owner, so the mod emulates what it does with the LOCAL impostor (measured on the game, 2026-12-03):
    //  - when the introduction ends the local impostor has 10 s (`cooldowns.kill` = 10.0 right after the intro), whatever the room's KillCooldown is;
    //  - during a meeting the timer does not run, and when the meeting ends it starts again from the room's full KillCooldown.
    private const float InitialKillCooldown = 10f;

    // End of the introduction (the local player can move): dummy impostors start with the game's initial cooldown.
    public static void OnMatchStart()
    {
        Plugin.Instance.Log.LogInfo($"[dummies] intro over: initial kill cooldown = {InitialKillCooldown}s (the room's KillCooldown is {Ticker.KillCooldownOption()}s)");
        SetImpostorTimers(InitialKillCooldown);
    }

    // End of a meeting: the cooldown restarts from the room's full value, as for the local impostor.
    public static void OnMeetingEnd()
    {
        var cd = Ticker.KillCooldownOption();
        Plugin.Instance.Log.LogInfo($"[dummies] meeting over: kill cooldown back to the room's {cd}s");
        SetImpostorTimers(cd);
    }

    private static void SetImpostorTimers(float seconds)
    {
        var list = PlayerControl.AllPlayerControls;
        if (list == null) return;
        foreach (var pc in list)
            if (pc.isDummy && pc.Data != null && !pc.Data.IsDead && pc.Data.Role != null && pc.Data.Role.IsImpostor) pc.SetKillTimer(seconds);
    }
    // "Empty" cosmetics (no hat, outfit, visor, pet or nameplate). A dummy player's appearance data comes with "missing"
    // ids; when the match starts the game walks through everyone's appearance (CosmeticsCache.ClearUnusedCosmetics) and throws
    // NullReferenceException, aborting the start. Filling in the known empty ids solves it.
    private static void FillOutfit(PlayerControl pc, BepInEx.Logging.ManualLogSource log)
    {
        var o = pc.Data?.DefaultOutfit;
        if (o == null) { log.LogWarning($"[dummies] player_{pc.PlayerId}: no DefaultOutfit"); return; }
        o.PlayerName = $"Bot{pc.PlayerId}";
        o.ColorId = pc.PlayerId % 12;
        o.HatId = "hat_NoHat";
        o.SkinId = "skin_None";
        o.VisorId = "visor_EmptyVisor";
        o.PetId = "pet_EmptyPet";
        o.NamePlateId = "nameplate_NoPlate";
        pc.SetName(o.PlayerName);
        pc.SetColor((byte)o.ColorId);
        log.LogInfo($"[dummies] player_{pc.PlayerId}: incomplete appearance? {o.IsIncomplete}");
    }

    public static int Add(int count)
    {
        var log = Plugin.Instance.Log;
        var client = AmongUsClient.Instance;
        var local = PlayerControl.LocalPlayer;
        if (client == null || local == null) { log.LogWarning("[dummies] no client/local player; join a room first."); return 0; }
        if (!client.AmHost) { log.LogWarning("[dummies] only the host can create dummy players."); return 0; }
        if (GameData.Instance == null) { log.LogWarning("[dummies] GameData does not exist yet."); return 0; }

        int added = 0;
        for (int i = 0; i < count; i++)
        {
            try
            {
                var pc = UnityEngine.Object.Instantiate(client.PlayerPrefab);
                pc.PlayerId = (byte)GameData.Instance.GetAvailableId();
                pc.isDummy = true;
                GameData.Instance.AddDummy(pc);
                // Ownerless (-2): if it were ours (AmOwner), it would read the local player's keyboard and walk along with them.
                client.Spawn(pc, -2, InnerNet.SpawnFlags.None);
                var ang = 2.0 * Math.PI * i / Math.Max(count, 1);
                var offset = new Vector2((float)Math.Cos(ang), (float)Math.Sin(ang)) * 0.8f; // spread in a circle
                var wanted = local.GetTruePosition() + offset;
                var placed = Ticker.PlaceBody(pc, wanted, local.GetTruePosition()); // in a circle around the local player, only at free points reachable in a straight line (in the lobby they fell on furniture and walls)
                log.LogInfo($"[dummies] position of player_{pc.PlayerId}: requested ({wanted.x:F2}, {wanted.y:F2}) -> ({placed.x:F2}, {placed.y:F2}); free now: {!Ticker.BodyBlocked(placed, 0.12f)}");
                FillOutfit(pc, log);
                added++;
                Created++;
                log.LogInfo($"[dummies] created player_{pc.PlayerId}");
            }
            catch (Exception e)
            {
                log.LogError($"[dummies] failed to create dummy player #{i + 1}: {e}");
                break;
            }
        }
        log.LogInfo($"[dummies] {added}/{count} created; players now: {PlayerControl.AllPlayerControls.Count}");
        return added;
    }
}

/// <summary>
/// When the match starts the game calls CosmeticsCache.ClearUnusedCosmetics (frees unused cosmetics from memory). With dummy
/// players created by the mod this throws NullReferenceException and aborts the start (CoStartGame). The routine is only a memory
/// optimisation, so the mod swallows the exception (Finalizer) for the match to go on, and logs the cache state for diagnostics.
/// </summary>
[HarmonyPatch(typeof(CosmeticsCache), nameof(CosmeticsCache.ClearUnusedCosmetics))]
internal static class ClearUnusedCosmeticsPatch
{
    public static void Prefix(CosmeticsCache __instance)
    {
        // The cache may be null here (probable cause of the original NullReference): do not access members without checking.
        var state = __instance == null ? "NULL INSTANCE" : $"initialized={__instance.initialized}";
        Plugin.Instance.Log.LogInfo($"[cosmetics] ClearUnusedCosmetics: {state}, players={PlayerControl.AllPlayerControls.Count}, dummies={Dummies.Created}");
    }

    public static Exception? Finalizer(Exception? __exception)
    {
        if (__exception != null)
            Plugin.Instance.Log.LogWarning($"[cosmetics] exception ignored in ClearUnusedCosmetics: {__exception.GetType().Name}: {__exception.Message}");
        return null; // null = suppresses the exception
    }
}

/// <summary>
/// Game UI automation, for the match director: (a) create a Local-mode room from the main menu and
/// (b) "Play Again" on the end-of-match screen. The steps wait for the scene to load (with a time limit) instead of giving up.
/// EXPERIMENTAL: the exact UI flow is discovered in the tests.
/// </summary>
internal static class UiAuto
{
    private enum Job { None, HostLocal, PlayAgain }
    private static Job _job;
    private static float _next;
    private static float _deadline;

    public static void StartHostLocal() => Begin(Job.HostLocal, 30f, "host_local");
    public static void StartPlayAgain() => Begin(Job.PlayAgain, 30f, "play_again");

    private static void Begin(Job job, float seconds, string name)
    {
        _job = job; _next = 0; _deadline = Time.unscaledTime + seconds; _clickedLocal = false; _nextWhy = 0;
        Plugin.Instance.Log.LogInfo($"[auto] {name}: starting");
    }

    private static void Fail(string why)
    {
        Plugin.Instance.Log.LogWarning($"[auto] {_job} failed: {why}");
        _job = Job.None;
    }

    public static void Tick()
    {
        if (_job == Job.None || Time.unscaledTime < _next) return;
        if (Time.unscaledTime > _deadline) { Fail("timed out waiting for the interface"); return; }
        try
        {
            if (_job == Job.HostLocal) TickHostLocal(); else TickPlayAgain();
        }
        catch (Exception e) { Fail(e.Message); }
    }

    private static void Wait(float s) => _next = Time.unscaledTime + s;

    private static bool _clickedLocal;
    private static float _nextWhy;

    private static void WhyWait(string why)
    {
        if (Time.unscaledTime < _nextWhy) return;
        _nextWhy = Time.unscaledTime + 5f;
        Plugin.Instance.Log.LogInfo($"[auto] waiting: {why}");
    }

    private static HostLocalGameButton? FindLocalHostButton()
    {
        // The same kind of button is used in Practice (FreePlay). Only the LOCAL mode one works: Practice does not create a room and does not go through the lobby.
        foreach (var b in UnityEngine.Object.FindObjectsOfType<HostLocalGameButton>())
            if (b != null && b.isActiveAndEnabled && b.NetworkMode == NetworkModes.LocalGame) return b;
        return null;
    }

    private static void TickHostLocal()
    {
        // Already on the Local mode create-room screen (e.g. came back from the match straight to it)? Host right away.
        var host = FindLocalHostButton();
        if (host != null)
        {
            host.OnClick();
            Plugin.Instance.Log.LogInfo("[auto] clicked Host (Local mode)");
            _job = Job.None;
            return;
        }
        // Main menu: "Local" button (it exists even when inactive; clicking it opens the create-room screen, as at the start).
        var mm = UnityEngine.Object.FindObjectOfType<MainMenuManager>();
        if (mm == null) { WhyWait("MainMenuManager not found (menu scene still loading?)"); Wait(0.5f); return; }
        var local = mm.playLocalButton;
        if (local != null && !_clickedLocal)
        {
            _clickedLocal = true;
            local.OnClick.Invoke();
            Plugin.Instance.Log.LogInfo("[auto] clicked Local");
            Wait(1.5f);
            return;
        }
        WhyWait($"Local mode host button has not appeared yet (Local exists={local != null}, already clicked={_clickedLocal})");
        Wait(0.5f);
    }

    private static void TickPlayAgain()
    {
        // End-of-match screen: there may be a "Continue" before "Play Again".
        var nav = UnityEngine.Object.FindObjectOfType<EndGameNavigation>();
        if (nav == null) { Wait(0.5f); return; }
        if (nav.PlayAgainButton != null && nav.PlayAgainButton.gameObject.activeInHierarchy)
        {
            var btn = nav.PlayAgainButton.GetComponent<PassiveButton>();
            if (btn != null) btn.OnClick.Invoke(); else nav.NextGame(); // the same as clicking the button
            Plugin.Instance.Log.LogInfo("[auto] clicked Play Again");
            _job = Job.None;
            return;
        }
        if (nav.ContinueButton != null && nav.ContinueButton.activeInHierarchy)
        {
            nav.ContinueButton.GetComponent<PassiveButton>()?.OnClick.Invoke();
            Plugin.Instance.Log.LogInfo("[auto] clicked Continue");
        }
        Wait(1.0f);
    }
}

/// <summary>Records who won when the game ends the match (GameManager.RpcEndGame) for the state and the reward.</summary>
[HarmonyPatch(typeof(GameManager), nameof(GameManager.RpcEndGame))]
internal static class EndGamePatch
{
    public static string? Winner;   // "crew" | "impostor" | null (match in progress)
    public static string? Reason;   // GameOverReason (e.g. ImpostorsByKill)
    public static bool Seen;        // Python has already received the "ended" state

    public static void Clear() { Winner = null; Reason = null; Seen = false; }

    public static void Prefix(GameOverReason __0)
    {
        try
        {
            var gm = GameManager.Instance;
            Winner = gm != null && gm.DidHumansWin(__0) ? "crew" : "impostor";
            Reason = __0.ToString();
            Seen = false;
            Plugin.Instance.Log.LogInfo($"[end] match ended: {Reason} -> winner {Winner}");
        }
        catch (Exception e) { Plugin.Instance.Log.LogError($"[end] could not read the result: {e.Message}"); }
    }
}

/// <summary>Fallback hook: if the hook on AmongUsClient.Update does not fit, the HudManager (lobby and match) keeps the mod alive.</summary>
[HarmonyPatch(typeof(HudManager), nameof(HudManager.Update))]
internal static class TickerHudFallback
{
    public static void Postfix() => Ticker.Postfix();
}

/// <summary>
/// Meeting aids, so a meeting does not stall the match (only with Python connected; `AutoVote` and `AutoProceed` in the configuration):
///  - vote: the dummies (they have no screen) and the local player vote for another living player at random. Not used at all when the assisted levels vote through the
///    semantic `target` (MeetingAssist), and never for the local player while it plays by mouse (virtual mouse active or the human interface).
///  - "Proceed": clicked after the result (the room host's click), except while the local player plays by mouse without the meeting assistance.
/// </summary>
internal static class AutoMeeting
{
    private static readonly System.Random Rng = new();
    private static float _next;

    public static void Tick()
    {
        var m = MeetingHud.Instance;
        if (m == null || !Server.Connected || Time.unscaledTime < _next) return;
        _next = Time.unscaledTime + 0.5f;
        try
        {
            if (Rt.AutoProceed && (AssistTasks.MeetingAssist || !(VMouse.Active || Rt.HumanUi)) && m.state == MeetingHud.MeetingStates.Results && m.ProceedButtonUi != null && m.ProceedButtonUi.isActiveAndEnabled)
            {
                Plugin.Instance.Log.LogInfo("[meeting] Proceed");
                m.HandleProceed();
                return;
            }
            if (AssistTasks.MeetingAssist || !Rt.AutoVote || (m.state != MeetingHud.MeetingStates.NotVoted && m.state != MeetingHud.MeetingStates.Voted)) return;
            var alive = new List<byte>();
            foreach (var pc in PlayerControl.AllPlayerControls) if (pc.Data != null && !pc.Data.IsDead) alive.Add(pc.PlayerId);
            foreach (var pc in PlayerControl.AllPlayerControls)
            {
                if (!(pc.isDummy || pc.AmOwner) || pc.Data == null || pc.Data.IsDead) continue; // the local player is also an agent
                if (pc.AmOwner && !pc.isDummy && (VMouse.Active || Rt.HumanUi)) continue; // with the virtual mouse the local player votes by clicking
                PlayerVoteArea? area = null;
                foreach (var a in m.playerStates) if (a.PlayerId == pc.PlayerId) { area = a; break; }
                if (area == null || area.DidVote) continue;
                var options = alive.FindAll(id => id != pc.PlayerId);
                if (options.Count == 0) continue;
                var target = options[Rng.Next(options.Count)];
                m.CmdCastVote(pc.PlayerId, target);
                Plugin.Instance.Log.LogInfo($"[meeting] player_{pc.PlayerId} voted for player_{target}");
            }
        }
        catch (Exception e) { Plugin.Instance.Log.LogError($"[meeting] error: {e.Message}"); }
    }
}

/// <summary>
/// `AutoCloseMinigames`: a minigame (emergency button, tasks) traps the local player (CanMove = false). With Python connected and the agent NOT playing by mouse
/// (no virtual mouse, no human interface), the mod closes a minigame nobody operates; at the assisted levels the task, repair and emergency-button minigames stay open (the assistance completes them).
/// It changes no rules: it only closes the interface.
/// </summary>
internal static class AutoMinigame
{
    private static float _next;
    private static string _lastType = "";

    public static void Tick()
    {
        if (!Rt.AutoCloseMinigames || VMouse.Active || Rt.HumanUi || !Server.Connected || Time.unscaledTime < _next) return; // with the virtual mouse the agent closes the minigames
        var mg = Minigame.Instance;
        if (mg == null) { _lastType = ""; return; }
        // Assisted: tasks and the emergency button stay open (the button closes by itself after calling the meeting; closing it earlier cancels the call).
        if (AssistTasks.Active && (mg.MyTask != null || AssistTasks.Armed || AssistTasks.EmergencyArmed || mg.TryCast<EmergencyMinigame>() != null)) return;
        _next = Time.unscaledTime + 0.5f;
        try
        {
            var type = mg.GetIl2CppType().Name;
            if (type != _lastType) { Plugin.Instance.Log.LogInfo($"[minigame] closing {type} (the environment does not operate minigames yet)"); _lastType = type; }
            TaskRecorder.MarkAuto();
            mg.Close();
        }
        catch (Exception e) { Plugin.Instance.Log.LogError($"[minigame] error while closing: {e.Message}"); }
    }
}

/// <summary>
/// Per-step cycle profile (performance diagnostics; off by default, turned on by Python with reset {"perf": true}).
/// Every 200 steps it writes a [perf] line with the averages: physics (waiting for the ticks), slack (Python + socket + frame wait),
/// applying actions, building the state (StateJson) and how many steps ended by deadline (physics stopped).
/// </summary>
internal static class Perf
{
    public static bool On;
    private const int Window = 200;
    private static long _lastComplete, _stepStart, _windowStart;
    private static int _stepStartFrame, _n, _byDeadline, _frames;
    private static double _gap, _apply, _wait, _state, _bodies, _gapReply, _gapNet, _gapFrame;
    private static int _gapN;

    public static long Now() => System.Diagnostics.Stopwatch.GetTimestamp();
    private static double Ms(long a, long b) => (b - a) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    public static void Reset()
    {
        _lastComplete = _stepStart = _windowStart = 0;
        _stepStartFrame = _n = _byDeadline = _frames = 0;
        _gap = _apply = _wait = _state = _bodies = _gapReply = _gapNet = _gapFrame = 0;
        _gapN = 0;
    }

    public static long ReplyWritten; // written by the socket thread when the previous step's reply went out

    public static void StepStart(long dequeued, long enqueued)
    {
        if (!On) return;
        var now = Now();
        if (_n == 0 && _windowStart == 0) _windowStart = now;
        if (_lastComplete != 0)
        {
            _gap += Ms(_lastComplete, dequeued);
            var written = ReplyWritten;
            if (written >= _lastComplete && enqueued >= written)
            {
                _gapReply += Ms(_lastComplete, written);   // the mod: from the step's completion until the reply goes out on the socket
                _gapNet += Ms(written, enqueued);          // Python + network: from the reply going out until the next request arrives
                _gapFrame += Ms(enqueued, dequeued);       // the mod: from the request arriving until the next frame serves it
                _gapN++;
            }
        }
        _apply += Ms(dequeued, now);
        _stepStart = now;
        _stepStartFrame = Time.frameCount;
    }

    public static void AddBodies(long t0) { if (On) _bodies += Ms(t0, Now()); }

    public static void StepDone(long stateStart, bool byDeadline)
    {
        if (!On || _stepStart == 0) return;
        var now = Now();
        _state += Ms(stateStart, now);
        _wait += Ms(_stepStart, stateStart);
        _frames += Time.frameCount - _stepStartFrame;
        if (byDeadline) _byDeadline++;
        _lastComplete = now;
        if (++_n >= Window) Flush(now);
    }

    private static void Flush(long now)
    {
        var secs = Ms(_windowStart, now) / 1000.0;
        Plugin.Instance.Log.LogInfo(
            $"[perf] {_n} steps in {secs:F1}s = {_n / secs:F1} steps/s | physics={_wait / _n:F1}ms frames/step={(double)_frames / _n:F1} " +
            $"| slack={_gap / _n:F1}ms = reply {_gapReply / Math.Max(_gapN, 1):F1} + Python/network {_gapNet / Math.Max(_gapN, 1):F1} + frame {_gapFrame / Math.Max(_gapN, 1):F1} | apply={_apply / _n:F2}ms | StateJson={_state / _n:F2}ms (bodies={_bodies / _n:F2}ms) " +
            $"| phase={Ticker.CurrentPhase()} | by deadline={_byDeadline}");
        var keepLast = _lastComplete;
        Reset();
        _lastComplete = keepLast;
        _windowStart = now;
    }
}

/// <summary>
/// SAFETY LOCK (Innersloth's mod policy: mods may not be used on official servers). The mod only operates in:
/// Local mode, Practice/Freeplay, or online play whose server is localhost, a private network (10.x, 172.16-31.x, 192.168.x) or is in
/// [Safety] AllowedHosts. Any other case (including being unable to verify) BLOCKS: nothing is controlled and the socket replies "blocked".
/// </summary>
internal static class Safety
{
    private static float _next;
    private static bool _allowed = true;
    private static string _why = "";

    public static bool Allowed { get { Refresh(); return _allowed; } }
    public static string Why => _why;

    private static void Refresh()
    {
        if (Time.unscaledTime < _next) return;
        _next = Time.unscaledTime + 0.5f;
        bool allowed = true;
        string why = "";
        // Without a visible stamp the mod does not operate (mod policy): the stamp failed to be created, or the stamp text is empty.
        if (Stamp.Tried && !Stamp.Ok) { allowed = false; why = "the mod stamp could not be shown"; }
        else if (OfficialStamp.Failed) { allowed = false; why = "the game's mod stamp could not be shown"; }
        else if (Plugin.ShowStampText.Value && string.IsNullOrWhiteSpace(Plugin.StampText.Value)) { allowed = false; why = "the mod stamp text is empty"; }
        try
        {
            var client = AmongUsClient.Instance;
            if (allowed && client != null && client.NetworkMode == NetworkModes.OnlineGame)
            {
                var hosts = RegionHosts();
                if (hosts.Count == 0) { allowed = false; why = "online server not identified"; }
                else foreach (var h in hosts) if (!HostAllowed(h)) { allowed = false; why = $"online server '{h}' is not local/private"; break; }
            }
        }
        catch (Exception e) { allowed = false; why = $"could not verify the server ({e.Message})"; } // when in doubt, block
        if (allowed != _allowed || why != _why)
            Plugin.Instance.Log.LogInfo($"[lock] {(allowed ? "released" : "BLOCKED: " + why)}");
        _allowed = allowed; _why = why;
    }

    internal static List<string> RegionHostsPublic() => RegionHosts();

    private static List<string> RegionHosts()
    {
        var hosts = new List<string>();
        var r = ServerManager.Instance?.CurrentRegion;
        if (r == null) return hosts;
        if (!string.IsNullOrEmpty(r.PingServer)) hosts.Add(Strip(r.PingServer));
        var servers = r.Servers;
        if (servers != null) foreach (var sv in servers) if (sv != null && !string.IsNullOrEmpty(sv.Ip)) hosts.Add(Strip(sv.Ip));
        return hosts;
    }

    private static string Strip(string url)
    {
        var h = url.Trim().ToLowerInvariant();
        var i = h.IndexOf("://", StringComparison.Ordinal);
        if (i >= 0) h = h.Substring(i + 3);
        var slash = h.IndexOf('/');
        if (slash >= 0) h = h.Substring(0, slash);
        var colon = h.LastIndexOf(':');
        if (colon > 0 && !h.StartsWith("[") && h.IndexOf(':') == colon) h = h.Substring(0, colon);
        return h;
    }

    internal static bool HostAllowed(string host)
    {
        if (host == "localhost" || host == "::1" || host == "[::1]") return true;
        if (IPAddress.TryParse(host, out var ip) && ip.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork)   // the private ranges only for IP addresses: a NAME like 10.example.com is not private
        {
            var b = ip.GetAddressBytes();
            if (b[0] == 127 || b[0] == 10 || (b[0] == 192 && b[1] == 168) || (b[0] == 172 && b[1] >= 16 && b[1] <= 31)) return true;
        }
        foreach (var extra in Plugin.AllowedHosts.Value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            if (host == extra.ToLowerInvariant()) return true;
        return false;
    }
}

/// <summary>
/// The mod's own IMGUI layer, lower left corner, always on top: the optional text stamp ([Stamp] ShowText, off by default), the LOCKED notice whenever the
/// mod is locked, and the demo overlay. The stamp the mod policy requires is the game's own (see <see cref="OfficialStamp"/>).
/// </summary>
internal class StampBehaviour : MonoBehaviour
{
    public StampBehaviour(IntPtr ptr) : base(ptr) { }

    private GUIStyle? _style;

    public void OnGUI()
    {
        if (_style == null)
        {
            _style = new GUIStyle(GUI.skin.label) { fontSize = 13, fontStyle = FontStyle.Bold };
            _style.normal.textColor = Color.white;
        }
        bool locked = !Safety.Allowed;
        if (Plugin.ShowStampText.Value || locked)
        {
            var text = (Plugin.ShowStampText.Value ? Plugin.StampText.Value : "AmongUs-RL") + (locked ? $"  |  LOCKED: {Safety.Why}" : "");
            var rect = new Rect(8f, Screen.height - 26f, Screen.width - 16f, 22f);
            GUI.color = new Color(0f, 0f, 0f, 0.75f);
            GUI.Label(new Rect(rect.x + 1f, rect.y + 1f, rect.width, rect.height), text, _style); // shadow, to read over any background
            GUI.color = new Color(1f, 1f, 1f, 0.9f);
            GUI.Label(rect, text, _style);
        }
        DrawDemo();
    }

    private GUIStyle? _demoStyle;
    private GUIStyle? _dotStyle;
    private bool _pointerBroken;

    // Demo (optional, off by default): text at the top and the virtual pointer drawn over the game's interface.
    private void DrawDemo()
    {
        if (!string.IsNullOrEmpty(Rt.DemoLabel))
        {
            if (_demoStyle == null)
            {
                _demoStyle = new GUIStyle(GUI.skin.label) { fontSize = 20, fontStyle = FontStyle.Bold, alignment = TextAnchor.MiddleCenter };
            }
            var r = new Rect(0f, 6f, Screen.width, 34f);
            GUI.color = new Color(0f, 0f, 0f, 0.8f);
            GUI.Label(new Rect(r.x + 2f, r.y + 2f, r.width, r.height), Rt.DemoLabel, _demoStyle);
            GUI.color = new Color(1f, 0.95f, 0.4f, 1f);
            GUI.Label(r, Rt.DemoLabel, _demoStyle);
        }
        if (Rt.ShowPointer && VMouse.Active && !_pointerBroken)
        {
            // GUI.DrawTexture does not exist in the game (method removed in the IL2CPP build): the target is a TEXT circle (GUI.Label), which works.
            try
            {
                if (_dotStyle == null) _dotStyle = new GUIStyle(GUI.skin.label) { fontSize = 44, alignment = TextAnchor.MiddleCenter };
                float x = VMouse.Norm.x * Screen.width, y = VMouse.Norm.y * Screen.height;
                int size = VMouse.IsDown ? 64 : 44;
                _dotStyle.fontSize = size;
                var r = new Rect(x - 40f, y - 40f, 80f, 80f);
                GUI.color = new Color(1f, 1f, 1f, 0.95f);
                GUI.Label(new Rect(r.x - 1.5f, r.y - 1.5f, r.width, r.height), "●", _dotStyle);
                GUI.Label(new Rect(r.x + 1.5f, r.y + 1.5f, r.width, r.height), "●", _dotStyle);
                GUI.color = VMouse.IsDown ? new Color(1f, 0.15f, 0.15f, 1f) : new Color(0.1f, 0.6f, 1f, 1f);
                GUI.Label(r, "●", _dotStyle);
            }
            catch (Exception e) { _pointerBroken = true; Plugin.Instance.Log.LogWarning($"[demo] could not draw the pointer: {e.Message}"); }
        }
    }
}

/// <summary>
/// The game's own mod stamp (`ModManager.ShowModStamp()`, top right), which Innersloth's mod policy asks to be shown during all of gameplay. It is turned
/// on as soon as the game's ModManager exists and checked every second (a scene change could hide it). If the game refuses, the mod locks itself.
/// </summary>
internal static class OfficialStamp
{
    private static float _next;
    public static bool Shown;
    public static bool Failed;

    public static void Ensure()
    {
        if (Time.unscaledTime < _next) return;
        _next = Time.unscaledTime + 1f;
        try
        {
            if (!DestroyableSingleton<ModManager>.InstanceExists) return; // early boot: the game has not built it yet
            var mm = DestroyableSingleton<ModManager>.Instance;
            if (mm.ModStamp == null || !mm.ModStamp.enabled || !mm.ModStamp.gameObject.activeInHierarchy) mm.ShowModStamp();
            if (!Shown) Plugin.Instance.Log.LogInfo("[stamp] the game's mod stamp is shown");
            Shown = true;
            Failed = false;
        }
        catch (Exception e)
        {
            if (!Failed) Plugin.Instance.Log.LogError($"[stamp] could not show the game's mod stamp: {e.Message}");
            Failed = true;
        }
    }
}

internal static class Stamp
{
    private static bool _created;
    public static bool Tried => _created;
    public static bool Ok;

    public static void Ensure()
    {
        if (_created) return;
        _created = true; // tries once; if it fails, the safety lock blocks the mod (no stamp, no operation)
        try
        {
            Il2CppInterop.Runtime.Injection.ClassInjector.RegisterTypeInIl2Cpp<StampBehaviour>();
            var go = new GameObject("AmongUsRL_Stamp");
            go.hideFlags = HideFlags.HideAndDontSave;
            UnityEngine.Object.DontDestroyOnLoad(go);
            go.AddComponent<StampBehaviour>();
            Ok = true;
            Plugin.Instance.Log.LogInfo("[stamp] mod stamp created");
        }
        catch (Exception e) { Plugin.Instance.Log.LogError($"[stamp] FAILED to create the stamp: {e}"); }
    }
}

/// <summary>
/// Task duration recorder (calibration of the assisted mode): when a task minigame opens and closes,
/// it notes type, step, real duration and whether the step was completed, in BepInEx/amongus-rl/task_durations.jsonl (outside the repository).
/// Read-only: it does not change the game. Minigames closed by the mod itself (AutoCloseMinigames) are marked "auto" and should be ignored.
/// </summary>
internal static class TaskRecorder
{
    private static float _openedAt;
    private static string _type = "", _length = "";
    private static int _stepBefore, _maxStep;
    private static bool _auto;
    private static PlayerTask? _task;

    public static void MarkAuto() => _auto = true;

    public static void OnBegin(PlayerTask? task)
    {
        try
        {
            if (task == null) return;
            var norm = task.TryCast<NormalPlayerTask>();
            _task = task;
            _type = task.TaskType.ToString();
            _length = norm?.Length.ToString() ?? "";
            _maxStep = norm?.MaxStep ?? 0;
            _stepBefore = task.TaskStep;
            _openedAt = Time.unscaledTime;
            _auto = false;
        }
        catch { /* the recorder must never get in the game's way */ }
    }

    public static void OnClose()
    {
        try
        {
            if (_openedAt == 0f || _task == null) return;
            var dt = Time.unscaledTime - _openedAt;
            var after = _task.TaskStep;
            var line = JsonSerializer.Serialize(new
            {
                t = DateTime.UtcNow.ToString("o"), type = _type, length = _length, step_before = _stepBefore, step_after = after,
                max_step = _maxStep, completed_step = after > _stepBefore, seconds = Math.Round(dt, 2), auto_closed = _auto,
                python_connected = Server.Connected, game_time_scale = Time.timeScale,
            });
            var dir = System.IO.Path.Combine(BepInEx.Paths.BepInExRootPath, "amongus-rl");
            System.IO.Directory.CreateDirectory(dir);
            System.IO.File.AppendAllText(System.IO.Path.Combine(dir, "task_durations.jsonl"), line + "\n");
            Plugin.Instance.Log.LogInfo($"[task] {_type} step {_stepBefore}->{after}/{_maxStep} in {dt:F1}s{(_auto ? " (closed by the mod)" : "")}");
            _openedAt = 0f;
            _task = null;
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[task] recorder: {e.Message}"); }
    }
}

[HarmonyPatch(typeof(Minigame), nameof(Minigame.Begin))]
internal static class TaskBeginPatch
{
    public static void Postfix(Minigame __instance, PlayerTask __0)
    {
        TaskRecorder.OnBegin(__0);
        AssistTasks.Arm(__instance, __0);
    }
}

[HarmonyPatch(typeof(Minigame), nameof(Minigame.CoStartClose))]
internal static class TaskClosePatch
{
    public static void Prefix() => TaskRecorder.OnClose();
}

[HarmonyPatch(typeof(Minigame), nameof(Minigame.ForceClose))]
internal static class TaskForceClosePatch
{
    public static void Prefix() => TaskRecorder.OnClose();
}

/// <summary>
/// Assisted tasks: the minigame opens normally and, after X seconds of GAME TIME, the mod completes the step through the game's own path
/// (NextStep) and closes the minigame. X comes from the configuration sent by Python (YAML: map > type > category > default). Off by default ("human").
/// It only applies to the local player (the dummies have no interface). Lab shortcut: the level shows up in the state ("assist").
/// </summary>
internal static class AssistTasks
{
    public static string Level = "human";
    public static bool Active => Level != "human";

    private static double _default = 8;
    public static double EmergencySeconds = 3;
    public static bool MeetingAssist;                 // vote through a semantic operation (instead of clicks); automatic Proceed
    private static bool _armedEmergency;
    private static bool _emergencyWaitLogged;
    private static EmergencyMinigame? _emergency;
    public static bool EmergencyArmed => _armedEmergency;
    private static readonly Dictionary<string, double> ByLength = new();
    private static readonly Dictionary<string, double> Tasks = new();
    private static readonly Dictionary<string, Dictionary<string, double>> Maps = new();
    // Types whose minigame does ALL the game's steps in a single opening (6 sheets, 20 asteroids, 5 reactor rounds): the time counts for the whole session.
    private static readonly HashSet<string> SingleSession = new();
    // Game seconds a sabotage repair takes at its console, per kind ("lights", "comms", "reactor", "oxygen"); a kind that is not listed takes the default.
    private static readonly Dictionary<string, double> Repairs = new();
    private static bool _armedRepair, _repairApplied;
    private static string _repairKind = "";
    private static int _repairConsole;

    private static bool _armed;
    private static bool _single;
    public static bool Armed => _armed || _armedRepair;   // an assisted task or repair is armed in the open minigame (the automatic close must not close it)
    private static double _remaining;
    private static NormalPlayerTask? _task;
    private static string _desc = "";

    public static void Disable()
    {
        if (Level != "human") Plugin.Instance.Log.LogInfo("[assist] off (human level)");
        Level = "human";
        MeetingAssist = false;
        _armed = false;
        _armedRepair = false;
        _armedEmergency = false;
    }

    public static void Configure(JsonElement cfg)
    {
        Level = cfg.TryGetProperty("level", out var lv) ? (lv.GetString() ?? "human") : "human";
        _default = cfg.TryGetProperty("default_seconds", out var d) ? d.GetDouble() : 8;
        EmergencySeconds = cfg.TryGetProperty("emergency_seconds", out var es) ? es.GetDouble() : 3;
        MeetingAssist = Level != "human" && (!cfg.TryGetProperty("meeting", out var meetingFlag) || meetingFlag.GetBoolean());
        ByLength.Clear(); Tasks.Clear(); Maps.Clear(); SingleSession.Clear(); Repairs.Clear();
        if (cfg.TryGetProperty("repairs", out var rp)) foreach (var kv in rp.EnumerateObject()) Repairs[kv.Name] = kv.Value.GetDouble();
        if (cfg.TryGetProperty("single_session", out var ss)) foreach (var t in ss.EnumerateArray()) { var n = t.GetString(); if (!string.IsNullOrEmpty(n)) SingleSession.Add(n); }
        if (cfg.TryGetProperty("by_length", out var bl)) foreach (var kv in bl.EnumerateObject()) ByLength[kv.Name] = kv.Value.GetDouble();
        if (cfg.TryGetProperty("tasks", out var tk)) foreach (var kv in tk.EnumerateObject()) Tasks[kv.Name] = kv.Value.GetDouble();
        if (cfg.TryGetProperty("maps", out var mp))
            foreach (var m in mp.EnumerateObject())
            {
                var table = new Dictionary<string, double>();
                if (m.Value.TryGetProperty("tasks", out var mt)) foreach (var kv in mt.EnumerateObject()) table[kv.Name] = kv.Value.GetDouble();
                Maps[m.Name] = table;
            }
        _armed = false;
        _armedRepair = false;
        NpcTasks.Reset();
        Plugin.Instance.Log.LogInfo($"[assist] level={Level}, default={_default}s, {Tasks.Count} global tasks, {Maps.Count} maps");
    }

    /// <summary>Game time (s) of a task, from the configured table (also used by the dummies' tasks, `NpcTasks`).</summary>
    internal static double SecondsFor(NormalPlayerTask norm) => Seconds(CurrentMap(), norm.TaskType.ToString(), norm.Length.ToString());

    internal static bool IsSingleSession(string type) => SingleSession.Contains(type);

    /// <summary>Game seconds a sabotage repair takes at the console (`repairs` in the YAML; the default time for a kind that is not listed; 0 at the instant level).</summary>
    internal static double RepairSeconds(string kind) => Level == "instant" ? 0 : Repairs.TryGetValue(kind, out var v) ? v : _default;

    private static string CurrentMap()
    {
        var o = GameOptionsManager.Instance?.currentNormalGameOptions;
        return o != null ? ((MapNames)o.MapId).ToString() : "";
    }

    public static double Seconds(string map, string type, string? length)
    {
        if (Level == "instant") return 0;
        if (Maps.TryGetValue(map, out var table) && table.TryGetValue(type, out var m)) return m;
        if (Tasks.TryGetValue(type, out var t)) return t;
        if (length != null && ByLength.TryGetValue(length, out var l)) return l;
        return _default;
    }

    public static void Arm(Minigame mg, PlayerTask? task)
    {
        try
        {
            if (!Active) return;
            var em = mg.TryCast<EmergencyMinigame>();
            if (em != null) // emergency button: opens normally and, after the time, calls the meeting through the minigame's own method
            {
                _emergency = em; _armedEmergency = true; _emergencyWaitLogged = false; _armed = false;
                _remaining = Level == "instant" ? 0 : EmergencySeconds;
                Plugin.Instance.Log.LogInfo($"[assist] emergency button: calls the meeting in {_remaining:F1}s of game time");
                return;
            }
            _armedEmergency = false;
            if (task == null) return;
            var norm = task.TryCast<NormalPlayerTask>();
            if (norm == null)
            {
                // A sabotage repair (lights, communications, reactor, oxygen): after the time at the console the mod sends the update the repair minigame would send. Other special tasks: not assisted.
                var kind = SabotageRepair.KindOfTask(task.TaskType);
                if (kind == null) return;
                _repairKind = kind;
                int cid = 0;
                try { cid = mg.Console != null ? mg.Console.ConsoleId : mg.ConsoleId; } catch { }
                _repairConsole = cid;
                _repairApplied = false;
                _remaining = RepairSeconds(kind);
                _armedRepair = true;
                Plugin.Instance.Log.LogInfo($"[assist] repair {kind} (console {_repairConsole}): done in {_remaining:F1}s of game time");
                return;
            }
            var type = task.TaskType.ToString();
            var secs = Seconds(CurrentMap(), type, norm.Length.ToString());
            _task = norm; _remaining = secs; _armed = true;
            _single = SingleSession.Contains(type);
            _desc = _single ? $"{type} (single session, steps {norm.taskStep + 1}-{norm.MaxStep})" : $"{type} (step {norm.taskStep + 1}/{norm.MaxStep})";
            Plugin.Instance.Log.LogInfo($"[assist] {_desc}: completes in {secs:F1}s of game time");
        }
        catch (Exception e) { Plugin.Instance.Log.LogWarning($"[assist] did not arm: {e.Message}"); }
    }

    private static string Try(Func<string?> f) { try { return f() ?? ""; } catch { return "?"; } }

    public static void OnFixedTick()
    {
        if (_armedEmergency)
        {
            try
            {
                if (Minigame.Instance == null || _emergency == null) { _armedEmergency = false; return; } // closed beforehand: cancels
                _remaining -= Time.fixedDeltaTime;
                if (_remaining > 0) return;
                // Like a person: it only "presses" when the game's button is active (there is an emergency cooldown at the start, a meeting limit, sabotage etc.).
                // Calling CallMeeting() with the button blocked does nothing.
                if (!_emergency.ButtonActive)
                {
                    if (!_emergencyWaitLogged)
                    {
                        _emergencyWaitLogged = true;
                        Plugin.Instance.Log.LogInfo($"[assist] emergency button blocked by the game (state={_emergency.state}); waiting for release: {Try(() => _emergency.StatusText?.text)}");
                    }
                    return;
                }
                _armedEmergency = false;
                _emergency.CallMeeting();
                Plugin.Instance.Log.LogInfo($"[assist] emergency meeting called (state={_emergency.state})");
            }
            catch (Exception e) { _armedEmergency = false; Plugin.Instance.Log.LogWarning($"[assist] emergency failed: {e.Message}"); }
            return;
        }
        if (_armedRepair)
        {
            try
            {
                var me = PlayerControl.LocalPlayer;
                if (Minigame.Instance == null || me == null || SabotageRepair.Active() != _repairKind)  // closed beforehand, or somebody else fixed it: cancels, without completing
                {
                    if (_repairApplied && me != null) SabotageRepair.Release(_repairKind, _repairConsole, me);
                    _armedRepair = false;
                    return;
                }
                _remaining -= Time.fixedDeltaTime;
                if (_remaining > 0) return;
                if (!_repairApplied)
                {
                    _repairApplied = SabotageRepair.Apply(_repairKind, _repairConsole, me);
                    Plugin.Instance.Log.LogInfo($"[assist] repair {_repairKind} sent");
                }
                if (_repairKind != "reactor") { Minigame.Instance.Close(); _armedRepair = false; }   // the reactor stays "held" until its second console has company
            }
            catch (Exception e) { _armedRepair = false; Plugin.Instance.Log.LogWarning($"[assist] repair failed: {e.Message}"); }
            return;
        }
        if (!_armed) return;
        try
        {
            var mg = Minigame.Instance;
            if (mg == null || _task == null) { _armed = false; return; } // the person/agent closed the minigame: cancels, without completing
            _remaining -= Time.fixedDeltaTime;
            if (_remaining > 0) return;
            _armed = false;
            // Completes through the game's own path (NextStep sends to the host on the last step). On a single-session task, the remaining steps go in together,
            // before closing: a player does all the items (sheets, asteroids, rounds) in the same opening.
            _task.NextStep();
            if (_single) for (int i = 0; i < 64 && _task.taskStep < _task.MaxStep; i++) _task.NextStep();
            mg.Close();
            Plugin.Instance.Log.LogInfo($"[assist] {_desc} completed");
        }
        catch (Exception e) { _armed = false; Plugin.Instance.Log.LogWarning($"[assist] failed to complete: {e.Message}"); }
    }
}
