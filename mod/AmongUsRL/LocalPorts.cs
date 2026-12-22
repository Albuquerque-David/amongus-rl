// Several copies of the game on one machine: each copy hosts its own local room, and every local room uses the same two UDP ports (the room's port, 22023, and its
// LAN announcement port, 22024), so a second copy could not open its room. With the environment variable AMONGUSRL_UDP_OFFSET (the launcher sets it for each extra
// copy), the mod adds the offset to those two ports through the game's own port settings, just before the game opens or joins the room.
// Networking only: no rule, timing or message of the game changes. Unset or 0 = the game's own ports (the default; one copy of the game needs nothing).
using System;
using HarmonyLib;
using InnerNet;

namespace AmongUsRL;

internal static class LocalPorts
{
    private const int RoomPort = 22023;
    private const int AnnouncePort = 22024;

    /// <summary>The shift of this copy's local room ports (0 = the game's own ports). 1 is refused: it would move the room port onto the announcement port, which a second patched call would shift again.</summary>
    public static readonly int Offset = int.TryParse(Environment.GetEnvironmentVariable("AMONGUSRL_UDP_OFFSET"), out var o) && o > 1 && o < 1000 ? o : 0;

    /// <summary>`port` shifted when it is one of the local room's two ports; any other port is returned as it is (so shifting twice changes nothing).</summary>
    public static int Shift(int port, string what)
    {
        if (Offset == 0 || (port != RoomPort && port != AnnouncePort)) return port;
        Plugin.Instance.Log.LogInfo($"[ports] {what}: {port} -> {port + Offset}");
        return port + Offset;
    }
}

[HarmonyPatch(typeof(InnerNetServer), nameof(InnerNetServer.StartAsLocalServer))]
internal static class LocalServerPortPatch
{
    private static void Prefix(InnerNetServer __instance) => __instance.Port = LocalPorts.Shift(__instance.Port, "local room");
}

[HarmonyPatch(typeof(InnerNetServer), nameof(InnerNetServer.StartAsServer))]
internal static class ServerPortPatch
{
    private static void Prefix(InnerNetServer __instance) => __instance.Port = LocalPorts.Shift(__instance.Port, "room");
}

[HarmonyPatch(typeof(InnerDiscover), nameof(InnerDiscover.StartAsServer))]
internal static class AnnouncePortPatch
{
    private static void Prefix(InnerDiscover __instance) => __instance.Port = LocalPorts.Shift(__instance.Port, "room announcement");
}

[HarmonyPatch(typeof(InnerDiscover), nameof(InnerDiscover.StartAsClient))]
internal static class DiscoverPortPatch
{
    private static void Prefix(InnerDiscover __instance) => __instance.Port = LocalPorts.Shift(__instance.Port, "room discovery");
}

[HarmonyPatch(typeof(InnerNetClient), nameof(InnerNetClient.SetEndpoint))]
internal static class EndpointPortPatch
{
    private static void Prefix(ref ushort __1) => __1 = (ushort)LocalPorts.Shift(__1, "client endpoint");
}

[HarmonyPatch(typeof(InnerNetClient), nameof(InnerNetClient.Connect))]
internal static class ConnectPortPatch
{
    private static void Prefix(InnerNetClient __instance) => __instance.networkPort = LocalPorts.Shift(__instance.networkPort, "client port");
}
