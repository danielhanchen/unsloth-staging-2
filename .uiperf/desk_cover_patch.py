"""Test build only: a debugging port for WebView2, and the holiday decorations on the first-run screen. desk_cover_patch.py REPO"""
import sys
from pathlib import Path
r = Path(sys.argv[1]) / "studio"
p = r / "src-tauri/src/gpu_rendering.rs"; s = p.read_text(encoding="utf-8"); a = 'msSmartScreenProtection,IntensiveWakeUpThrottling"'; assert s.count(a) == 1; p.write_text(s.replace(a, a[:-1] + ' --remote-debugging-port=9345"'), encoding="utf-8")
p = r / "frontend/src/app/provider.tsx"; s = p.read_text(encoding="utf-8"); a = "  const shell = (\n    <>\n"; assert s.count(a) == 1; s = s.replace(a, a + '      <HolidaySnow page="login" />\n'); i = 'import { isTauri } from "@/lib/api-base";\n'; assert s.count(i) == 1; p.write_text(s.replace(i, i + 'import { HolidaySnow } from "@/features/holiday";\n'), encoding="utf-8"); print("patched")
