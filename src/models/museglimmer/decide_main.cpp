// src/models/museglimmer/decide_main.cpp - basalt-decide: decision reads (decide.hpp) over stdin and stdout.
//   basalt-decide PACK READOUT [--gpus 2]
// PACK.vision-fp4, when there is such a file, holds the image encoder's matrices in FP4: the pictures are then read in W4A4.
// READOUT: fp32 [codes][n_embd], little endian, nothing else. A request on stdin is int32s: the state's tokens, the number of
// questions, the number of pictures (-1: the last request's again), each question's tokens, all the token ids, then per picture
// its width and height and its RGB bytes. A picture stands in for a run of <|patch|> tokens of the state, one for each of its
// cells (vision::plan_image). Its reply on stdout: the milliseconds and those of them its pictures took (fp32), then per question
// the codes' logits (fp32 [questions][codes]); milliseconds of -1 and no logits for a request refused (the reason on stderr).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: basalt-decide PACK READOUT [--gpus 2]\n"), 2;
    const int cards = argc > 4 && std::strcmp(argv[3], "--gpus") == 0 ? std::atoi(argv[4]) : 1;
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = mg::kChunk, req.sessions = 1, req.kv = "fp16", req.vision = true;
    req.vram_reserve_mib = 256, req.vram_reserve_given = true;   // nothing else grows: one read's buffers are all allocated at start
    if (cards == 2) {
        req.gpus.mode = program::GpuMode::Tensor;
        for (int i = 0; i < 2; ++i) {
            model::GpuCards::Card c;
            c.device = c.index = i, c.label = "GPU " + std::to_string(i);
            size_t free = 0, total = 0;
            if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) return std::fprintf(stderr, "no GPU %d\n", i), 1;
            c.free = free;
            req.gpus.cards.push_back(c);
        }
        cudaSetDevice(0);
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) return std::fprintf(stderr, "start: %s\n", e.message.c_str()), 1;
    if (const model::Result e = started.sessions.front()->prepare(); !e.ok()) return std::fprintf(stderr, "session: %s\n", e.message.c_str()), 1;
    auto& s = static_cast<mg::Session&>(*started.sessions.front());   // the adapter's only session type

    std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
    const size_t E = (size_t) s.width();
    const size_t bytes = f ? (size_t) f.tellg() : 0, codes = bytes / (E * 4);
    if (codes == 0 || bytes % (E * 4)) return std::fprintf(stderr, "%s: not fp32 rows of %zu\n", argv[2], E), 1;
    std::vector<float> w(codes * E);
    f.seekg(0).read(reinterpret_cast<char*>(w.data()), (std::streamsize) bytes);
    if (!f) return std::fprintf(stderr, "%s: cannot read\n", argv[2]), 1;
    const float mult = s.out_mult(), cap = s.softcap();
    if (const std::string fp4 = std::string(argv[1]) + ".vision-fp4"; std::filesystem::exists(fp4))
        if (const model::Result e = s.fp4_encoder(fp4); !e.ok()) return std::fprintf(stderr, "pictures: %s\n", e.message.c_str()), 1;
    {   // the encoder's weights, and its room for the largest picture a request brings (1,638,400 pixels), before the first
        const mg::vision::Rgb blank{1280, 1280, std::vector<uint8_t>(1280 * 1280 * 3)};
        if (const model::Result e = s.decide_pictures({&blank, 1}); !e.ok()) return std::fprintf(stderr, "pictures: %s\n", e.message.c_str()), 1;
    }
    std::fprintf(stderr, "ready: %zu codes, multiplier %.8f, softcap %g\n", codes, mult, cap);

    const auto in = [](std::vector<int32_t>& v) { return std::fread(v.data(), 4, v.size(), stdin) == v.size(); };
    std::vector<int32_t> head(3);
    std::vector<mg::vision::Rgb> pictures;
    while (in(head)) {
        if (head[0] < 1 || head[1] < 1 || head[0] > 1 << 20 || head[1] > 1 << 16 || head[2] < -1 || head[2] > 1 << 10) return std::fprintf(stderr, "a bad request\n"), 1;
        std::vector<int32_t> blocks((size_t) head[1]);
        if (!in(blocks)) return 1;
        int64_t n = head[0];
        for (int32_t b : blocks) {
            if (b < 1 || b > 1 << 20) return std::fprintf(stderr, "a bad request\n"), 1;
            n += b;
        }
        std::vector<int32_t> tokens((size_t) n);
        if (!in(tokens)) return 1;
        std::vector<float> rows(blocks.size() * E), out(blocks.size() * codes);
        pictures.resize((size_t) std::max(head[2], 0));
        for (mg::vision::Rgb& p : pictures) {
            std::vector<int32_t> size(2);
            if (!in(size) || size[0] < 1 || size[1] < 1 || (int64_t) size[0] * size[1] > 1 << 26) return std::fprintf(stderr, "a bad picture\n"), 1;
            p.w = size[0], p.h = size[1], p.px.resize((size_t) p.w * p.h * 3);
            if (std::fread(p.px.data(), 1, p.px.size(), stdin) != p.px.size()) return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto since = [&] { return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        model::Result e = head[2] < 0 ? model::Result{} : s.decide_pictures(pictures);
        float ms[2] = {0, since()};
        if (e.ok()) e = s.decide(tokens.data(), head[0], blocks, rows.data());
        for (size_t b = 0; e.ok() && b < blocks.size(); ++b)
            for (size_t c = 0; c < codes; ++c) {
                const float *x = &rows[b * E], *y = &w[c * E];
                float acc[16] = {};
                for (size_t i = 0; i + 16 <= E; i += 16)
                    for (size_t j = 0; j < 16; ++j) acc[j] += x[i + j] * y[i + j];
                float sum = 0;
                for (float v : acc) sum += v;
                sum *= mult;
                out[b * codes + c] = cap > 0 ? cap * std::tanh(sum / cap) : sum;
            }
        ms[0] = since();
        if (!e.ok()) std::fprintf(stderr, "refused: %s\n", e.message.c_str()), ms[0] = -1;
        std::fwrite(ms, 4, 2, stdout);
        if (e.ok()) std::fwrite(out.data(), 4, out.size(), stdout);
        std::fflush(stdout);
    }
    return 0;
}
