Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type -TypeDefinition @'
using System; using System.Text; using System.Collections.Generic; using System.Runtime.InteropServices;
public static class Wins {
  delegate bool P(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] static extern bool EnumWindows(P p, IntPtr l);
  [DllImport("user32.dll")] static extern bool EnumChildWindows(IntPtr h, P p, IntPtr l);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowTextW(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassNameW(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] static extern int GetWindowThreadProcessId(IntPtr h, out int pid);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  static string T(IntPtr h) { var s = new StringBuilder(400); GetWindowTextW(h, s, 400); var c = new StringBuilder(200); GetClassNameW(h, c, 200); return "'" + s + "' [" + c + "]"; }
  public static List<string> All() { var r = new List<string>(); EnumWindows((h, l) => { int pid; GetWindowThreadProcessId(h, out pid); if (IsWindowVisible(h)) { r.Add(h + " pid " + pid + " " + T(h)); if (T(h).Contains("#32770") || T(h).ToLower().Contains("smart") || T(h).ToLower().Contains("open file")) EnumChildWindows(h, (x, m) => { r.Add("     child " + T(x)); return true; }, IntPtr.Zero); } return true; }, IntPtr.Zero); return r; }
}
'@
