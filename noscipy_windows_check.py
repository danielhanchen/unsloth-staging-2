"""noscipy_windows_check.py REPO: run with Studio's own python. Prints one line per feature and the native files of the packages loaded."""
import importlib.util, os, subprocess, sys
REPO = sys.argv[1]; sys.path[:0] = [REPO, os.path.join(REPO, "studio", "backend")]
NAMES = ("scipy", "sklearn", "numba", "llvmlite", "librosa")

def start(): 
    from utils.subprocess_compat import survive_refused_windows_libraries; survive_refused_windows_libraries()
def training():
    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset
    m, t = FastLanguageModel.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2", max_seq_length=64, load_in_4bit=False)
    m = FastLanguageModel.get_peft_model(m, r=4, target_modules=["q_proj", "v_proj"])
    r = SFTTrainer(model=m, processing_class=t, train_dataset=Dataset.from_dict({"text": ["hello world, this is a test"] * 8}), args=SFTConfig(output_dir="noscipy_out", max_steps=2, per_device_train_batch_size=2, report_to="none", dataset_text_field="text", dataset_num_proc=1)).train()
    return r.training_loss
def audio_dataset():
    import io, numpy as np, soundfile as sf
    from utils.datasets.audio_decode import ensure_audio_decoding
    assert ensure_audio_decoding()
    from datasets import Audio, Dataset
    n = []
    for fmt in ("WAV", "MP3", "FLAC"):
        b = io.BytesIO(); sf.write(b, 0.3 * np.sin(np.arange(44100) / 16), 44100, format=fmt)
        n.append(len(Dataset.from_dict({"audio": [{"path": None, "bytes": b.getvalue()}]}).cast_column("audio", Audio(sampling_rate=16000))[0]["audio"]["array"]))
    return n
def outetts():
    import whisper, dac, pystoi, torch_stoi, pyloudnorm, numpy as np
    return whisper.timing.dtw_cpu(np.eye(4)).shape, round(float(pyloudnorm.Meter(24000).integrated_loudness(np.sin(np.arange(48000) / 9))), 3)
def embeddings():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(["hello"]).shape
def chroma():
    from diffusers import FlowMatchEulerDiscreteScheduler
    s = FlowMatchEulerDiscreteScheduler(use_beta_sigmas=True); s.set_timesteps(4); return s.sigmas.tolist()
def recipe():
    import core.data_recipe, numpy as np
    from data_designer.engine.sampling_gen.data_sources.sources import load_sampler
    s = load_sampler("gaussian", mean=5, stddev=2); s.rng = np.random.RandomState(3); return s.sample(2).tolist()
def chat():
    from core.inference import tools
    out = tools._python_exec("from sklearn.linear_model import Ridge\nprint('sklearn ran')", session_id="noscipy").strip()
    assert out == "sklearn ran" or out.startswith("Not run:"), out
    return out

ALL = (training, audio_dataset, outetts, embeddings, chroma, recipe, chat)
if len(sys.argv) > 2:
    start(); print("RESULT", {f.__name__: f for f in ALL}[sys.argv[2]]())
    import psutil
    files = [m.path for m in psutil.Process().memory_maps() if any(os.sep + n + s in m.path for n in NAMES for s in (os.sep, ".libs"))]
    print("RESULT native files of the packages loaded:", len(files), files[:3]); sys.exit()
from utils.code_integrity import smart_app_control_is_on
print("Smart App Control on:", smart_app_control_is_on(), "| installed before:", [n for n in NAMES if importlib.util.find_spec(n)])
for f in ALL:
    p = subprocess.run([sys.executable, __file__, REPO, f.__name__], capture_output=True, text=True, encoding="utf-8", errors="replace")
    said = [l[7:] for l in p.stdout.splitlines() if l.startswith("RESULT ")] or p.stderr.strip().splitlines()[-3:]
    print("PASS" if p.returncode == 0 else "FAIL", f.__name__, " | ".join(said)[:400], flush=True)
print("installed after:", [n for n in NAMES if importlib.util.find_spec(n)])
