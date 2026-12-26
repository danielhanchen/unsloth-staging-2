"""Does the driver rule of unslothai/unsloth#24922 hand freed video memory back, what does it cost, and whom does it touch?
A headless EGL program runs under the name WebKitWebProcess (the rule's) and under another name, with and without the rule file in $HOME/.nv."""
import json, os, pathlib, shutil, subprocess, tempfile, sys
C = r'''
#define EGL_EGLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static int used(){FILE*f=popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits","r");int v=0;if(f){if(fscanf(f,"%d",&v)!=1)v=-1;pclose(f);}return v;}
static GLuint fb;
static GLuint mk(int w,int h){GLuint t;glGenTextures(1,&t);glBindTexture(GL_TEXTURE_2D,t);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,0);glBindFramebuffer(GL_FRAMEBUFFER,fb);glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,t,0);glViewport(0,0,w,h);glClearColor(.2,.4,.6,1);glClear(GL_COLOR_BUFFER_BIT);return t;}
int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(){EGLDeviceEXT d[16];EGLint n=0;PFNEGLQUERYDEVICESEXTPROC q=(void*)eglGetProcAddress("eglQueryDevicesEXT");PFNEGLGETPLATFORMDISPLAYEXTPROC g=(void*)eglGetProcAddress("eglGetPlatformDisplayEXT");
 if(!q||!g||!q(16,d,&n)||n<1){printf("{\"error\":\"no EGL device\"}\n");return 2;}
 EGLDisplay D=0;const char*R="";for(int i=0;i<n;i++){D=g(EGL_PLATFORM_DEVICE_EXT,d[i],0);EGLint a,b;if(!eglInitialize(D,&a,&b))continue;eglBindAPI(EGL_OPENGL_API);EGLint ca[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_NONE};EGLConfig c;EGLint nc=0;eglChooseConfig(D,ca,&c,1,&nc);EGLContext x=eglCreateContext(D,nc?c:EGL_NO_CONFIG_KHR,EGL_NO_CONTEXT,0);if(!x||!eglMakeCurrent(D,0,0,x))continue;R=(char*)glGetString(GL_RENDERER);if(strstr(R,"NVIDIA")||strstr((char*)glGetString(GL_VENDOR),"NVIDIA"))break;R="";}
 if(!*R){printf("{\"error\":\"no NVIDIA GL\"}\n");return 3;}
 glGenFramebuffers(1,&fb);GLuint w=mk(64,64);glFinish();int m0=used();GLuint t[40];for(int i=0;i<40;i++)t[i]=mk(2560,1440);glFinish();int m1=used();glBindFramebuffer(GL_FRAMEBUFFER,0);glDeleteTextures(40,t);glFinish();sleep(2);int m2=used();
 double*a=malloc(sizeof(double)*600),*b=malloc(sizeof(double)*600),*c1=malloc(sizeof(double)*600);
 for(int i=0;i<600;i++){double s=now();GLuint x=mk(2560,1440);glBindFramebuffer(GL_FRAMEBUFFER,0);glDeleteTextures(1,&x);glFinish();a[i]=now()-s;}
 for(int i=0;i<600;i++){double s=now();GLuint x=mk(512,512);glBindFramebuffer(GL_FRAMEBUFFER,0);glDeleteTextures(1,&x);glFinish();b[i]=now()-s;}
 GLuint k=mk(2560,1440);for(int i=0;i<600;i++){double s=now();glClearColor(i%2,0,0,1);glClear(GL_COLOR_BUFFER_BIT);glFinish();c1[i]=now()-s;}
 qsort(a,600,8,cmp);qsort(b,600,8,cmp);qsort(c1,600,8,cmp);
 printf("{\"renderer\":\"%s\",\"driver\":\"%s\",\"start\":%d,\"held\":%d,\"freed\":%d,\"new_1440p_ms\":[%.3f,%.3f],\"new_512_ms\":[%.3f,%.3f],\"reused_1440p_ms\":[%.3f,%.3f]}\n",R,(char*)glGetString(GL_VERSION),m0,m1,m2,a[300],a[594],b[300],b[594],c1[300],c1[594]);return 0;}
'''
RULE = '''# Written by Unsloth. Turn it off in Settings > Appearance > Rendering.
{
    "rules": [
        {
            "pattern": { "feature": "procname", "matches": "WebKitWebProcess" },
            "profile": [ "GLVidHeapReuseRatio", 0 ]
        }
    ]
}
'''
def sh(c): r = subprocess.run(c, shell=True, capture_output=True, text=True); return r.returncode, (r.stdout + r.stderr)[-1500:]
print(sh("nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv; ls /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu 2>/dev/null | grep -i -E 'nvidia' | tr '\\n' ' '; ls /usr/share/glvnd/egl_vendor.d /etc/glvnd/egl_vendor.d 2>/dev/null")[1], flush=True)
print(sh("(command -v gcc && ls /usr/include/EGL/egl.h) || (apt-get update -qq; apt-get install -y -qq gcc)")[0], sh("apt-get install -y -qq libegl-dev libopengl-dev libgl-dev libegl1 libopengl0 2>&1 | tail -2")[1], flush=True)
d = pathlib.Path(tempfile.mkdtemp()); (d/"p.c").write_text(C); print(sh("echo LD=$LD_LIBRARY_PATH; ls -la /usr/lib64-nvidia/lib*GL* /usr/lib/x86_64-linux-gnu/lib*GL* 2>/dev/null | awk '{print $9,$10,$11}'")[1], flush=True)
for link in ("env -u LD_LIBRARY_PATH gcc", "env -u LD_LIBRARY_PATH gcc -Wl,--unresolved-symbols=ignore-in-shared-libs", "gcc -Wl,--unresolved-symbols=ignore-in-shared-libs"):
    rc, out = sh(f"{link} -O1 -o {d}/WebKitWebProcess {d}/p.c -L/usr/lib/x86_64-linux-gnu -lEGL -lOpenGL"); print(link, rc, out[-600:], flush=True)
    if rc == 0: break
if rc: sys.exit(1)
shutil.copy(d/"WebKitWebProcess", d/"OtherApp"); icd = pathlib.Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
env0 = dict(os.environ)
if not icd.exists(): j = d/"10_nvidia.json"; j.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'); env0["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(j)
# The machine's own EGL loader first: the driver folder carries an older copy of it.
env0["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:/usr/lib64-nvidia"
for paths in (env0["LD_LIBRARY_PATH"], "/usr/lib64-nvidia:/usr/lib/x86_64-linux-gnu"):
    p = subprocess.run([str(d/"OtherApp")], env={**env0, "LD_LIBRARY_PATH": paths}, capture_output=True, text=True, timeout=300); print("probe", paths, p.returncode, p.stdout[-300:], p.stderr[-300:], flush=True)
    if '"renderer"' in p.stdout: env0["LD_LIBRARY_PATH"] = paths; break
rows = []
for rep in range(3):
    for rule in ((False, True) if rep % 2 == 0 else (True, False)):
        for name in ("WebKitWebProcess", "OtherApp"):
            h = pathlib.Path(tempfile.mkdtemp()); (h/".nv").mkdir()
            if rule: r = h/".nv/nvidia-application-profiles-rc.d/unsloth-studio"; r.parent.mkdir(); r.write_text(RULE)
            p = subprocess.run([str(d/name)], env={**env0, "HOME": str(h)}, capture_output=True, text=True, timeout=300); o = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": p.stderr[-300:], "rc": p.returncode}
            rows.append({"rep": rep, "rule": rule, "name": name, **o}); print(json.dumps(rows[-1]), flush=True)
pathlib.Path("nv_pool.json").write_text(json.dumps(rows, indent=1)); print("DONE")
