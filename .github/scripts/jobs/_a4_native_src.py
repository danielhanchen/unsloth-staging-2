# C++ source of the fused CPU AdamW4bit step (prototype, bit-exact with unsloth/optimizers/adamw_4bit.py _step_4bit_torch).
SOURCE = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <mutex>

static constexpr int64_t BLOCK = 128;

static inline uint32_t hash32(uint64_t idx, uint32_t seedmix) {
    uint32_t x = (uint32_t)(idx & 0xFFFFFFFFull) ^ seedmix;
    x = x ^ (x >> 16);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15);
    x = x * 0x846CA68Bu;
    return x ^ (x >> 16);
}
static inline float nanmax(float a, float b) { return (std::isnan(a) || a > b) ? a : (std::isnan(b) ? b : (a > b ? a : b)); }
static inline float nanmin(float a, float b) { return (std::isnan(a) || a < b) ? a : (std::isnan(b) ? b : (a < b ? a : b)); }

static inline float load_w(const float* p, int64_t i) { return p[i]; }
static inline float load_w(const uint16_t* p, int64_t i) { uint32_t b = ((uint32_t)p[i]) << 16; float f; std::memcpy(&f, &b, 4); return f; }

template <typename T>
static void run(T* p, const T* g, uint8_t* mc, float* ms, uint8_t* vc, float* vs, float* vcol, int64_t n, int64_t cols,
                const float* tab, float b1, float omb1, float b2, float omb2, float eps, float wdf, float step_size,
                float inv_bc2, uint32_t mix_sr, uint32_t mix_round) {
    const float* nf4 = tab;          // 0..15
    const float* mids = tab + 16;    // 16..30
    const float* lv = tab + 32;      // 32..47
    const int64_t width = cols ? cols : BLOCK;
    const int64_t rows = n / width;
    std::vector<float> col_old, col_new;
    if (cols) {
        col_old.assign(vcol, vcol + cols);
        col_new.assign(cols, 0.0f);
        std::mutex mu;
        at::parallel_for(0, rows, std::max<int64_t>(1, 65536 / width), [&](int64_t r0, int64_t r1) {
            std::vector<float> loc(cols, 0.0f);
            for (int64_t r = r0; r < r1; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t e = r * cols + c;
                    float nb = nanmin(vs[e / BLOCK], col_old[c]);
                    uint8_t byte = vc[(e / BLOCK) * 64 + (e % 64)];
                    int code = ((e % BLOCK) < 64) ? (byte & 15) : (byte >> 4);
                    float sq = lv[code] * nb;
                    float gg = load_w(g, e);
                    float s = std::sqrt(b2 * (sq * sq) + omb2 * (gg * gg));
                    loc[c] = nanmax(loc[c], s);
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            for (int64_t c = 0; c < cols; ++c) col_new[c] = nanmax(col_new[c], loc[c]);
        });
    }
    const int64_t nblocks = n / BLOCK;
    at::parallel_for(0, nblocks, 64, [&](int64_t blk0, int64_t blk1) {
        float S[BLOCK], M[BLOCK], NN[BLOCK], R[BLOCK];
        int Q[BLOCK];
        for (int64_t blk = blk0; blk < blk1; ++blk) {
            const int64_t e0 = blk * BLOCK;
            const uint8_t* vb = vc + blk * 64;
            const uint8_t* mb = mc + blk * 64;
            const float vsc = vs[blk], msc = ms[blk];
            float vsn = 0.0f; bool first = true;
            for (int64_t j = 0; j < BLOCK; ++j) {
                const int64_t e = e0 + j;
                float nb = vsc;
                if (cols) nb = nanmin(nb, col_old[e % cols]);
                int vcode = j < 64 ? (vb[j] & 15) : (vb[j - 64] >> 4);
                int mcode = j < 64 ? (mb[j] & 15) : (mb[j - 64] >> 4);
                float sq = lv[vcode] * nb;
                float gg = load_w(g, e);
                float s = std::sqrt(b2 * (sq * sq) + omb2 * (gg * gg));
                float m = nf4[mcode] * msc;
                m = b1 * (m * (sq + eps)) + omb1 * gg;
                float x = load_w(p, e) * wdf - step_size * m / (s * inv_bc2 + eps);
                if constexpr (std::is_same<T, float>::value) {
                    p[e] = x;
                } else {
                    uint32_t bits; std::memcpy(&bits, &x, 4);
                    bits = (bits + (hash32((uint64_t)e, mix_round) & 0xFFFFu)) & 0xFFFF0000u;
                    p[e] = (uint16_t)(bits >> 16);
                }
                S[j] = s; M[j] = m;
                vsn = first ? s : nanmax(vsn, s); first = false;
            }
            float msn = 0.0f; first = true;
            for (int64_t j = 0; j < BLOCK; ++j) {
                const int64_t e = e0 + j;
                float nn = vsn;
                if (cols) nn = nanmin(nn, col_new[e % cols]);
                float s = S[j];
                int k = 0;
                for (int c = 1; c < 16; ++c) k += (s >= nn * lv[c]) ? 1 : 0;
                if (!(nn > 0.0f)) k = 0;
                float lo = nn * lv[k], hi = nn * lv[k + 1 > 15 ? 15 : k + 1];
                float u = (float)(hash32((uint64_t)e, mix_sr) >> 8) * (1.0f / 16777216.0f);
                int q = k + (((hi > lo) && (u * (hi - lo) < s - lo)) ? 1 : 0);
                Q[j] = q;
                float r = M[j] / (lv[q] * nn + eps);
                R[j] = r;
                float a = std::fabs(r);
                msn = first ? a : nanmax(msn, a); first = false;
            }
            uint8_t* vbo = vc + blk * 64;
            uint8_t* mbo = mc + blk * 64;
            for (int64_t j = 0; j < 64; ++j) vbo[j] = (uint8_t)(Q[j] | (Q[j + 64] << 4));
            int QM[BLOCK];
            for (int64_t j = 0; j < BLOCK; ++j) {
                int c = 0;
                for (int k = 0; k < 15; ++k) c += (R[j] > msn * mids[k]) ? 1 : 0;
                QM[j] = c;
            }
            for (int64_t j = 0; j < 64; ++j) mbo[j] = (uint8_t)(QM[j] | (QM[j + 64] << 4));
            vs[blk] = vsn;
            ms[blk] = msn;
        }
    });
    if (cols) std::memcpy(vcol, col_new.data(), cols * sizeof(float));
}

void step4(torch::Tensor p, torch::Tensor g, torch::Tensor mc, torch::Tensor ms, torch::Tensor vc, torch::Tensor vs,
           torch::Tensor vcol, int64_t cols, torch::Tensor tab, double b1, double b2, double eps, double wdf,
           double step_size, double inv_bc2, int64_t seed) {
    const int64_t n = p.numel();
    const uint32_t mix_sr = (uint32_t)(((uint64_t)seed * 0x9E3779B9ull) & 0xFFFFFFFFull);
    const uint32_t mix_round = (uint32_t)(((uint64_t)(seed + 1) * 0x9E3779B9ull) & 0xFFFFFFFFull);
    float* vcolp = cols ? vcol.data_ptr<float>() : nullptr;
    const float fb1 = (float)b1, fomb1 = (float)(1.0 - b1), fb2 = (float)b2, fomb2 = (float)(1.0 - b2);
    if (p.scalar_type() == at::kFloat) {
        run<float>(p.data_ptr<float>(), g.data_ptr<float>(), mc.data_ptr<uint8_t>(), ms.data_ptr<float>(),
                   vc.data_ptr<uint8_t>(), vs.data_ptr<float>(), vcolp, n, cols, tab.data_ptr<float>(), fb1, fomb1,
                   fb2, fomb2, (float)eps, (float)wdf, (float)step_size, (float)inv_bc2, mix_sr, mix_round);
    } else {
        TORCH_CHECK(p.scalar_type() == at::kBFloat16);
        run<uint16_t>((uint16_t*)p.data_ptr(), (const uint16_t*)g.data_ptr(), mc.data_ptr<uint8_t>(), ms.data_ptr<float>(),
                      vc.data_ptr<uint8_t>(), vs.data_ptr<float>(), vcolp, n, cols, tab.data_ptr<float>(), fb1, fomb1,
                      fb2, fomb2, (float)eps, (float)wdf, (float)step_size, (float)inv_bc2, mix_sr, mix_round);
    }
}
"""
CPP_DECL = "void step4(torch::Tensor p, torch::Tensor g, torch::Tensor mc, torch::Tensor ms, torch::Tensor vc, torch::Tensor vs, torch::Tensor vcol, int64_t cols, torch::Tensor tab, double b1, double b2, double eps, double wdf, double step_size, double inv_bc2, int64_t seed);"
