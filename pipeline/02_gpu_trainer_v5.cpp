// Layer 2: Zero-Dependency Native OpenCL GPU Trainer for OTHE v5 (RTX 3050 / NVIDIA / AMD / Intel)
// Loads OpenCL.dll (Windows) or libOpenCL.so.1 (Linux) dynamically at runtime — ZERO SDK install needed!
// Compiles pipeline/kernels/ntuple_train_v5.cl onto GPU and trains all 16 phases JOINTLY against
// exact smooth-phase linear interpolation + inter-phase temporal smoothness + AdamW!
//
// Modes:
//   Single board (for overlapped CPU<->GPU pipelining):
//     02_gpu_trainer_v5 --shard <board_i.shard> --out-board <board_i.v5b>
//                       [--replay <prev_shard>:<wt>] [--epochs 24] [--batch 8192] [--lr 0.06] [--tv 0.0015]
//   Assemble 3 trained boards into OTHE v5 model (+ optional unseen H2H gate):
//     02_gpu_trainer_v5 --assemble <b0.v5b> <b1.v5b> <b2.v5b> --out <models/eval_20xu_v5_base.bin>
//                       [--gate <ref_eval.bin>] [--seed-off 0]
//   All-in-one 3-board shard directory:
//     02_gpu_trainer_v5 --shards <shard_dir> --out <models/eval_20xu_v5_base.bin>
//                       [--replay-dir <prev_dir>:<wt>] [--epochs 24] [--batch 8192] [--gate <ref_eval.bin>]
//   Exit code 42 if no OpenCL GPU is available (orchestrator automatically falls back to CPU C++ trainer).

#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define CL_API_CALL __stdcall
#else
#include <dlfcn.h>
#define CL_API_CALL
#endif

// Minimal OpenCL 1.2 ABI definitions (zero external SDK headers!)
typedef int32_t   cl_int;
typedef uint32_t  cl_uint;
typedef uint64_t  cl_ulong;
typedef uint32_t  cl_bool;
typedef uint64_t  cl_bitfield;
typedef void*     cl_platform_id;
typedef void*     cl_device_id;
typedef void*     cl_context;
typedef void*     cl_command_queue;
typedef void*     cl_mem;
typedef void*     cl_program;
typedef void*     cl_kernel;
typedef void*     cl_event;

static constexpr cl_int      CL_SUCCESS = 0;
static constexpr cl_bitfield CL_DEVICE_TYPE_GPU = (1ULL << 2);
static constexpr cl_uint     CL_PLATFORM_NAME = 0x0902;
static constexpr cl_uint     CL_PLATFORM_VENDOR = 0x0903;
static constexpr cl_uint     CL_DEVICE_NAME = 0x102B;
static constexpr cl_uint     CL_DEVICE_VENDOR = 0x102C;
static constexpr cl_uint     CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
static constexpr cl_uint     CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
static constexpr cl_uint     CL_PROGRAM_BUILD_LOG = 0x1183;
static constexpr cl_bitfield CL_MEM_READ_WRITE = (1ULL << 0);
static constexpr cl_bitfield CL_MEM_READ_ONLY  = (1ULL << 2);
static constexpr cl_bitfield CL_MEM_COPY_HOST_PTR = (1ULL << 5);

struct OpenCLApi {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    cl_int (CL_API_CALL *GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL *GetPlatformInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL *GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL *GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (CL_API_CALL *CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (CL_API_CALL *CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*) = nullptr;
    cl_program (CL_API_CALL *CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (CL_API_CALL *GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_kernel (CL_API_CALL *CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_mem (CL_API_CALL *CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (CL_API_CALL *EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *Finish)(cl_command_queue) = nullptr;
    cl_int (CL_API_CALL *ReleaseMemObject)(cl_mem) = nullptr;
    cl_int (CL_API_CALL *ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (CL_API_CALL *ReleaseProgram)(cl_program) = nullptr;
    cl_int (CL_API_CALL *ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (CL_API_CALL *ReleaseContext)(cl_context) = nullptr;

    template <typename T>
    bool sym(T& dst, const char* name) {
#ifdef _WIN32
        dst = reinterpret_cast<T>(GetProcAddress(lib, name));
#else
        dst = reinterpret_cast<T>(dlsym(lib, name));
#endif
        return dst != nullptr;
    }

    bool load() {
#ifdef _WIN32
        lib = LoadLibraryA("OpenCL.dll");
#else
        lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
        if (!lib) lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
        if (!lib) return false;
        return sym(GetPlatformIDs, "clGetPlatformIDs") &&
               sym(GetPlatformInfo, "clGetPlatformInfo") &&
               sym(GetDeviceIDs, "clGetDeviceIDs") &&
               sym(GetDeviceInfo, "clGetDeviceInfo") &&
               sym(CreateContext, "clCreateContext") &&
               sym(CreateCommandQueue, "clCreateCommandQueue") &&
               sym(CreateProgramWithSource, "clCreateProgramWithSource") &&
               sym(BuildProgram, "clBuildProgram") &&
               sym(GetProgramBuildInfo, "clGetProgramBuildInfo") &&
               sym(CreateKernel, "clCreateKernel") &&
               sym(CreateBuffer, "clCreateBuffer") &&
               sym(EnqueueWriteBuffer, "clEnqueueWriteBuffer") &&
               sym(EnqueueReadBuffer, "clEnqueueReadBuffer") &&
               sym(SetKernelArg, "clSetKernelArg") &&
               sym(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel") &&
               sym(Finish, "clFinish") &&
               sym(ReleaseMemObject, "clReleaseMemObject") &&
               sym(ReleaseKernel, "clReleaseKernel") &&
               sym(ReleaseProgram, "clReleaseProgram") &&
               sym(ReleaseCommandQueue, "clReleaseCommandQueue") &&
               sym(ReleaseContext, "clReleaseContext");
    }
};

#pragma pack(push, 1)
struct ShardHeaderV1 {
    char     magic[4];
    uint32_t version;
    uint32_t board_idx;
    uint32_t max_empties;
    uint64_t blocked;
    uint32_t n_pats;
    uint32_t n_phases;
    uint32_t phase_stride;
    uint32_t n_samples;
};
struct ShardPatDescV1 {
    uint8_t len;
    uint8_t n_syms;
    uint8_t sq[8][10];
};
struct ShardSampleV1 {
    uint64_t me;
    uint64_t opp;
    float    target;
    int16_t  emp;
    int16_t  weight_q;
};
#pragma pack(pop)

struct OccDescCL {
    uint32_t pat_off;
    uint8_t  len;
    uint8_t  sq[10];
    uint8_t  pad;
};
static_assert(sizeof(OccDescCL) == 16, "OccDescCL must be 16 bytes");
static_assert(sizeof(ShardSampleV1) == 24, "ShardSampleV1 must be 24 bytes");

struct LoadedShard {
    ShardHeaderV1 hdr{};
    std::vector<ShardPatDescV1> pats;
    std::vector<ShardSampleV1> samples;
    uint32_t primary_count = 0; // clean primary CPU shard count; holdout val comes STRICTLY from primary!
};

static bool load_shard(const std::string& path, LoadedShard& out, float weight_scale = 1.0f) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("ERROR opening shard %s\n", path.c_str()); return false; }
    ShardHeaderV1 h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1 || std::memcmp(h.magic, "SHRD", 4) != 0 || h.version != 1) {
        std::fclose(f);
        std::printf("ERROR invalid shard header %s\n", path.c_str());
        return false;
    }
    std::vector<ShardPatDescV1> pats(h.n_pats);
    if (std::fread(pats.data(), sizeof(ShardPatDescV1), h.n_pats, f) != h.n_pats) {
        std::fclose(f);
        return false;
    }
    std::vector<ShardSampleV1> s(h.n_samples);
    if (h.n_samples > 0 && std::fread(s.data(), sizeof(ShardSampleV1), h.n_samples, f) != h.n_samples) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    if (std::fabs(weight_scale - 1.0f) > 1e-4f) {
        for (auto& x : s) {
            int wq = static_cast<int>(std::round(static_cast<float>(x.weight_q) * weight_scale));
            x.weight_q = static_cast<int16_t>(std::clamp(wq, 1, 16384));
        }
    }
    if (out.samples.empty()) {
        out.hdr = h;
        out.pats = std::move(pats);
        out.samples = std::move(s);
        out.primary_count = h.n_samples;
    } else {
        if (out.hdr.blocked != h.blocked || out.hdr.phase_stride != h.phase_stride) {
            std::printf("ERROR replay shard topology mismatch!\n");
            return false;
        }
        // Insert auxiliary/replay samples BEFORE the clean 5% primary holdout tail!
        uint32_t prim_val = std::max<uint32_t>(1, out.primary_count / 20u);
        size_t ins_pos = (out.samples.size() > prim_val) ? (out.samples.size() - prim_val) : out.samples.size();
        out.samples.insert(out.samples.begin() + ins_pos, s.begin(), s.end());
        out.hdr.n_samples = static_cast<uint32_t>(out.samples.size());
    }
    return true;
}

static std::vector<int32_t> build_swap_map(const LoadedShard& sh) {
    static int sw8[6561], sw10[59049];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 6561; ++i) {
            int t = i, inv = 0, p3 = 1;
            for (int k = 0; k < 8; ++k) { int d = t % 3; inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3; p3 *= 3; t /= 3; }
            sw8[i] = inv;
        }
        for (int i = 0; i < 59049; ++i) {
            int t = i, inv = 0, p3 = 1;
            for (int k = 0; k < 10; ++k) { int d = t % 3; inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3; p3 *= 3; t /= 3; }
            sw10[i] = inv;
        }
        init = true;
    }
    std::vector<int32_t> map(sh.hdr.phase_stride, 0);
    uint32_t off = 0;
    for (uint32_t p = 0; p < sh.hdr.n_pats; ++p) {
        uint32_t nst = (sh.pats[p].len == 10) ? 59049u : 6561u;
        const int* sw = (sh.pats[p].len == 10) ? sw10 : sw8;
        for (uint32_t st = 0; st < nst; ++st) map[off + st] = static_cast<int32_t>(off + sw[st]);
        off += nst;
    }
    return map;
}

struct GpuEnv {
    OpenCLApi cl;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    cl_kernel k_meta = nullptr, k_fb = nullptr, k_adam_w = nullptr, k_adam_sc = nullptr, k_anti = nullptr, k_val = nullptr;
    cl_kernel k_anchor_w = nullptr, k_anchor_sc = nullptr;
    cl_kernel k_eval_d2 = nullptr, k_sp_d2 = nullptr, k_match_d3 = nullptr;
    std::string dev_name;
    bool is_nvidia = false;

    bool init(const std::string& kernel_path) {
        if (!cl.load()) { std::printf("[GPU] OpenCL runtime not found.\n"); return false; }
        cl_uint nplat = 0;
        if (cl.GetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) return false;
        std::vector<cl_platform_id> plats(nplat);
        cl.GetPlatformIDs(nplat, plats.data(), nullptr);

        int best_rank = -1;
        for (auto p : plats) {
            char pname[256] = {0};
            cl.GetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(pname), pname, nullptr);
            cl_uint ndev = 0;
            if (cl.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
            std::vector<cl_device_id> devs(ndev);
            cl.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr);
            for (auto d : devs) {
                char dname[256] = {0}, dvend[256] = {0};
                cl.GetDeviceInfo(d, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
                cl.GetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof(dvend), dvend, nullptr);
                std::string s = std::string(pname) + " " + dname + " " + dvend;
                int rank = 1;
                bool nv = (s.find("NVIDIA") != std::string::npos || s.find("GeForce") != std::string::npos || s.find("RTX") != std::string::npos);
                if (nv) rank = 3;
                else if (s.find("AMD") != std::string::npos || s.find("Radeon") != std::string::npos) rank = 2;
                if (rank > best_rank) {
                    best_rank = rank;
                    dev = d;
                    dev_name = dname;
                    is_nvidia = nv;
                }
            }
        }
        if (!dev) { std::printf("[GPU] No OpenCL GPU device detected.\n"); return false; }

        cl_uint cus = 0; cl_ulong vram = 0;
        cl.GetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
        cl.GetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, nullptr);
        std::printf("[GPU] Active Device: %s | CUs=%u | VRAM=%llu MB | PTX_Atomic=%s\n",
                    dev_name.c_str(), cus, (unsigned long long)(vram >> 20), is_nvidia ? "ON" : "CAS");

        cl_int err = 0;
        ctx = cl.CreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !ctx) return false;
        q = cl.CreateCommandQueue(ctx, dev, 0, &err);
        if (err != CL_SUCCESS || !q) return false;

        std::ifstream ifs(kernel_path);
        if (!ifs) { std::printf("[GPU] Cannot read kernel %s\n", kernel_path.c_str()); return false; }
        std::stringstream ss; ss << ifs.rdbuf();
        std::string src = ss.str();
        const char* psrc = src.c_str();
        size_t slen = src.size();

        auto try_build = [&](const char* opts) -> bool {
            if (prog) { cl.ReleaseProgram(prog); prog = nullptr; }
            prog = cl.CreateProgramWithSource(ctx, 1, &psrc, &slen, &err);
            if (err != CL_SUCCESS || !prog) return false;
            cl_int berr = cl.BuildProgram(prog, 1, &dev, opts, nullptr, nullptr);
            if (berr != CL_SUCCESS) {
                size_t lsz = 0;
                cl.GetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
                std::string log(lsz, '\0');
                if (lsz > 0) cl.GetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
                std::printf("[GPU] BuildProgram('%s') failed (%d):\n%s\n", opts, berr, log.c_str());
                return false;
            }
            return true;
        };

        if (is_nvidia) {
            if (!try_build("-cl-fast-relaxed-math -DUSE_NV_PTX_ATOMIC")) {
                std::printf("[GPU] Falling back to portable CAS atomic_add_f32...\n");
                if (!try_build("-cl-fast-relaxed-math")) return false;
            }
        } else {
            if (!try_build("-cl-fast-relaxed-math")) return false;
        }

        k_meta      = cl.CreateKernel(prog, "extract_meta_kernel", &err);              if (err != CL_SUCCESS) return false;
        k_fb        = cl.CreateKernel(prog, "forward_backward_batch_kernel", &err);    if (err != CL_SUCCESS) return false;
        k_adam_w    = cl.CreateKernel(prog, "adamw_smooth_step_kernel", &err);         if (err != CL_SUCCESS) return false;
        k_adam_sc   = cl.CreateKernel(prog, "adamw_scalars_step_kernel", &err);        if (err != CL_SUCCESS) return false;
        k_anchor_w  = cl.CreateKernel(prog, "adamw_anchor_step_kernel", &err);         if (err != CL_SUCCESS) return false;
        k_anchor_sc = cl.CreateKernel(prog, "adamw_anchor_scalars_step_kernel", &err); if (err != CL_SUCCESS) return false;
        k_anti      = cl.CreateKernel(prog, "antisym_shrink_kernel", &err);            if (err != CL_SUCCESS) return false;
        k_val       = cl.CreateKernel(prog, "eval_val_rmse_kernel", &err);             if (err != CL_SUCCESS) return false;
        k_eval_d2   = cl.CreateKernel(prog, "gpu_eval_d2_kernel", &err);               if (err != CL_SUCCESS) return false;
        k_sp_d2     = cl.CreateKernel(prog, "gpu_selfplay_d2_kernel", &err);           if (err != CL_SUCCESS) return false;
        k_match_d3  = cl.CreateKernel(prog, "gpu_match_d3_kernel", &err);              if (err != CL_SUCCESS) return false;
        return true;
    }

    ~GpuEnv() {
        if (k_meta) cl.ReleaseKernel(k_meta);
        if (k_fb) cl.ReleaseKernel(k_fb);
        if (k_adam_w) cl.ReleaseKernel(k_adam_w);
        if (k_adam_sc) cl.ReleaseKernel(k_adam_sc);
        if (k_anchor_w) cl.ReleaseKernel(k_anchor_w);
        if (k_anchor_sc) cl.ReleaseKernel(k_anchor_sc);
        if (k_anti) cl.ReleaseKernel(k_anti);
        if (k_val) cl.ReleaseKernel(k_val);
        if (k_eval_d2) cl.ReleaseKernel(k_eval_d2);
        if (k_sp_d2) cl.ReleaseKernel(k_sp_d2);
        if (k_match_d3) cl.ReleaseKernel(k_match_d3);
        if (prog) cl.ReleaseProgram(prog);
        if (q) cl.ReleaseCommandQueue(q);
        if (ctx) cl.ReleaseContext(ctx);
    }
};

static void save_single_board_v5b(const std::string& path, const TrainedBoardEval& tb) {
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { std::printf("ERROR writing %s\n", tmp.c_str()); std::exit(1); }
    const char magic[4] = {'O', 'T', 'B', '5'};
    uint8_t nph = static_cast<uint8_t>(tb.n_phases);
    uint8_t me  = static_cast<uint8_t>(tb.max_empties);
    uint8_t np  = static_cast<uint8_t>(tb.n_pats);
    std::fwrite(magic, 1, 4, f);
    std::fwrite(&nph, 1, 1, f);
    std::fwrite(&tb.blocked, 8, 1, f);
    std::fwrite(&me, 1, 1, f);
    std::fwrite(&np, 1, 1, f);
    for (int p = 0; p < tb.n_pats; ++p) {
        uint8_t plen = tb.pat_len[p], ns = tb.n_syms[p];
        std::fwrite(&plen, 1, 1, f);
        std::fwrite(&ns, 1, 1, f);
        for (int si = 0; si < ns; ++si) std::fwrite(tb.sq[p][si], 1, plen, f);
    }
    for (int ph = 0; ph < tb.n_phases; ++ph) {
        std::fwrite(tb.scalars[ph], 2, 7, f);
        std::fwrite(tb.w.data() + static_cast<size_t>(ph) * tb.phase_stride, 2, tb.phase_stride, f);
    }
    std::fclose(f);
    std::remove(path.c_str());
    std::rename(tmp.c_str(), path.c_str());
}

static bool load_single_board_v5b(const std::string& path, TrainedBoardEval& tb) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4]{}; uint8_t nph = 0, me = 0, np = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "OTB5", 4) != 0 ||
        std::fread(&nph, 1, 1, f) != 1 || std::fread(&tb.blocked, 8, 1, f) != 1 ||
        std::fread(&me, 1, 1, f) != 1 || std::fread(&np, 1, 1, f) != 1) {
        std::fclose(f); return false;
    }
    tb.max_empties = me; tb.n_phases = nph; tb.n_pats = np;
    tb.model_version = 5; tb.smooth_phases = true;
    uint32_t stride = 0;
    for (int p = 0; p < np; ++p) {
        uint8_t plen = 0, ns = 0;
        if (std::fread(&plen, 1, 1, f) != 1 || std::fread(&ns, 1, 1, f) != 1) { std::fclose(f); return false; }
        tb.pat_len[p] = plen; tb.n_syms[p] = ns; tb.pat_off[p] = stride;
        stride += (plen == 10) ? 59049u : 6561u;
        for (int si = 0; si < ns; ++si) {
            if (std::fread(tb.sq[p][si], 1, plen, f) != plen) { std::fclose(f); return false; }
        }
    }
    tb.phase_stride = stride;
    tb.w.resize(static_cast<size_t>(nph) * stride);
    for (int ph = 0; ph < nph; ++ph) {
        if (std::fread(tb.scalars[ph], 2, 7, f) != 7 ||
            std::fread(tb.w.data() + static_cast<size_t>(ph) * stride, 2, stride, f) != stride) {
            std::fclose(f); return false;
        }
    }
    std::fclose(f);
    tb.build_pext_luts();
    tb.loaded = true;
    return true;
}

static void save_eval_v5_bank(const PatternEvalBank& bank, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::printf("ERROR writing %s\n", path.c_str()); std::exit(1); }
    const char magic[4] = {'O', 'T', 'H', 'E'};
    uint8_t ver = 5, nb = 3, nph = static_cast<uint8_t>(bank.boards[0].n_phases);
    std::fwrite(magic, 1, 4, f);
    std::fwrite(&ver, 1, 1, f);
    std::fwrite(&nb, 1, 1, f);
    std::fwrite(&nph, 1, 1, f);
    for (int i = 0; i < 3; ++i) {
        const auto& tb = bank.boards[i];
        uint8_t me = static_cast<uint8_t>(tb.max_empties), np = static_cast<uint8_t>(tb.n_pats);
        std::fwrite(&tb.blocked, 8, 1, f);
        std::fwrite(&me, 1, 1, f);
        std::fwrite(&np, 1, 1, f);
        for (int p = 0; p < tb.n_pats; ++p) {
            uint8_t plen = tb.pat_len[p], ns = tb.n_syms[p];
            std::fwrite(&plen, 1, 1, f);
            std::fwrite(&ns, 1, 1, f);
            for (int si = 0; si < ns; ++si) std::fwrite(tb.sq[p][si], 1, plen, f);
        }
        for (int ph = 0; ph < tb.n_phases; ++ph) {
            std::fwrite(tb.scalars[ph], 2, 7, f);
            std::fwrite(tb.w.data() + static_cast<size_t>(ph) * tb.phase_stride, 2, tb.phase_stride, f);
        }
    }
    std::fclose(f);
}

// Build stabilizer-folded OccDescCL (96 -> 54-60 occs) + single-load interleaved short2 pairs for GPU inference!
// 100.000% bit-exact vs unfolded eval_v5_raw_cl while cutting global VRAM transactions by 3.2-3.5x!
static void build_gpu_folded_inference(const TrainedBoardEval& tb,
                                       std::vector<OccDescCL>& out_occs,
                                       std::vector<int16_t>& out_wp_s2) {
    static constexpr uint32_t P3[10] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683};
    const int nph = tb.n_phases;
    const uint32_t stride = tb.phase_stride;
    std::vector<int16_t> folded(static_cast<size_t>(nph) * stride, 0);
    out_occs.clear();

    for (int p = 0; p < tb.n_pats; ++p) {
        int len = tb.pat_len[p], ns = tb.n_syms[p];
        uint32_t nst = (len == 10) ? 59049u : 6561u;
        uint32_t off = tb.pat_off[p];

        std::vector<std::vector<int>> groups;
        for (int si = 0; si < ns; ++si) {
            uint64_t mk = 0;
            for (int k = 0; k < len; ++k) mk |= (1ULL << tb.sq[p][si][k]);
            int found = -1;
            for (int gi = 0; gi < static_cast<int>(groups.size()); ++gi) {
                uint64_t gmk = 0;
                for (int k = 0; k < len; ++k) gmk |= (1ULL << tb.sq[p][groups[gi][0]][k]);
                if (gmk == mk) { found = gi; break; }
            }
            if (found >= 0) groups[found].push_back(si);
            else groups.push_back({si});
        }

        using Perm = std::array<uint8_t, 10>;
        std::vector<Perm> ref_perms;
        bool uniform = (groups.size() < static_cast<size_t>(ns));
        for (size_t gi = 0; gi < groups.size() && uniform; ++gi) {
            int base = groups[gi][0];
            std::vector<Perm> gp;
            for (int s : groups[gi]) {
                Perm pr{};
                for (int k = 0; k < len; ++k) {
                    uint8_t idx = 255;
                    for (int j = 0; j < len; ++j) if (tb.sq[p][base][j] == tb.sq[p][s][k]) { idx = static_cast<uint8_t>(j); break; }
                    if (idx == 255) { uniform = false; break; }
                    pr[k] = idx;
                }
                if (!uniform) break;
                gp.push_back(pr);
            }
            if (!uniform) break;
            std::sort(gp.begin(), gp.end());
            if (gi == 0) ref_perms = std::move(gp);
            else if (gp != ref_perms) uniform = false;
        }

        if (uniform && ref_perms.size() > 1) {
            Perm id{}; for (int k = 0; k < len; ++k) id[k] = static_cast<uint8_t>(k);
            std::vector<std::vector<uint32_t>> pmaps;
            for (const auto& pr : ref_perms) {
                if (pr == id) continue;
                std::vector<uint32_t> mp(nst);
                for (uint32_t st = 0; st < nst; ++st) {
                    uint32_t t = st, digs[10];
                    for (int k = 0; k < len; ++k) { digs[k] = t % 3u; t /= 3u; }
                    uint32_t mst = 0;
                    for (int k = 0; k < len; ++k) mst += digs[pr[k]] * P3[k];
                    mp[st] = mst;
                }
                pmaps.push_back(std::move(mp));
            }
            for (int ph = 0; ph < nph; ++ph) {
                const int16_t* src = tb.w.data() + static_cast<size_t>(ph) * stride + off;
                int16_t* dst = folded.data() + static_cast<size_t>(ph) * stride + off;
                for (uint32_t st = 0; st < nst; ++st) {
                    int32_t s32 = src[st];
                    for (const auto& mp : pmaps) s32 += src[mp[st]];
                    dst[st] = static_cast<int16_t>(std::clamp<int32_t>(s32, -32767, 32767));
                }
            }
            for (const auto& g : groups) {
                OccDescCL d{}; d.pat_off = off; d.len = static_cast<uint8_t>(len);
                std::memcpy(d.sq, tb.sq[p][g[0]], len);
                out_occs.push_back(d);
            }
        } else {
            for (int ph = 0; ph < nph; ++ph) {
                std::memcpy(folded.data() + static_cast<size_t>(ph) * stride + off,
                            tb.w.data() + static_cast<size_t>(ph) * stride + off,
                            nst * sizeof(int16_t));
            }
            for (int si = 0; si < ns; ++si) {
                OccDescCL d{}; d.pat_off = off; d.len = static_cast<uint8_t>(len);
                std::memcpy(d.sq, tb.sq[p][si], len);
                out_occs.push_back(d);
            }
        }
    }

    // Interleave {ph, min(ph+1, nph-1)} as packed short2 pairs!
    out_wp_s2.resize(static_cast<size_t>(nph) * stride * 2u);
    for (int ph = 0; ph < nph; ++ph) {
        int ph1 = std::min(ph + 1, nph - 1);
        const int16_t* w0 = folded.data() + static_cast<size_t>(ph) * stride;
        const int16_t* w1 = folded.data() + static_cast<size_t>(ph1) * stride;
        int16_t* dst = out_wp_s2.data() + static_cast<size_t>(ph) * stride * 2u;
        for (uint32_t j = 0; j < stride; ++j) {
            dst[2u * j + 0] = w0[j];
            dst[2u * j + 1] = w1[j];
        }
    }
}

static bool train_board_on_gpu(GpuEnv& gpu, const LoadedShard& sh, TrainedBoardEval& tb,
                               const TrainedBoardEval* init_tb,
                               int epochs, int batch_size, float lr0, float ridge, float lambda_tv, float shrink_prior,
                               double& out_train_rmse, double& out_val_rmse, float l2_anchor = 0.0f) {
    auto t0 = Clock::now();
    const uint32_t n_samples = sh.hdr.n_samples;
    const uint32_t prim_val  = std::max<uint32_t>(1, (sh.primary_count > 0 ? sh.primary_count : n_samples) / 20u);
    const uint32_t n_val     = std::min<uint32_t>(prim_val, n_samples / 2u);
    const uint32_t n_train   = n_samples - n_val;
    const uint32_t stride    = sh.hdr.phase_stride;
    const uint32_t n_phases  = sh.hdr.n_phases;
    const size_t   tot_w     = static_cast<size_t>(n_phases) * stride;
    Topology topo = Topology::build(sh.hdr.blocked);

    // Populate metadata & flattened OccDescCL table
    tb.blocked = sh.hdr.blocked;
    tb.max_empties = static_cast<int>(sh.hdr.max_empties);
    tb.n_phases = static_cast<int>(n_phases);
    tb.n_pats = static_cast<int>(sh.hdr.n_pats);
    tb.model_version = 5;
    tb.smooth_phases = true;
    tb.phase_stride = stride;
    std::vector<OccDescCL> occs;
    uint32_t off = 0;
    for (uint32_t p = 0; p < sh.hdr.n_pats; ++p) {
        tb.pat_len[p] = sh.pats[p].len;
        tb.n_syms[p]  = sh.pats[p].n_syms;
        tb.pat_off[p] = off;
        for (uint8_t si = 0; si < sh.pats[p].n_syms; ++si) {
            std::memcpy(tb.sq[p][si], sh.pats[p].sq[si], sh.pats[p].len);
            OccDescCL d{};
            d.pat_off = off;
            d.len = sh.pats[p].len;
            std::memcpy(d.sq, sh.pats[p].sq[si], sh.pats[p].len);
            occs.push_back(d);
        }
        off += (sh.pats[p].len == 10) ? 59049u : 6561u;
    }
    const int n_occs = static_cast<int>(occs.size());
    auto swap_map = build_swap_map(sh);

    auto& cl = gpu.cl;
    cl_int err = 0;
    auto mk_buf = [&](cl_bitfield flags, size_t bytes, void* host = nullptr) -> cl_mem {
        cl_mem m = cl.CreateBuffer(gpu.ctx, flags, bytes, host, &err);
        if (err != CL_SUCCESS || !m) { std::printf("[GPU] CreateBuffer(%zu) err=%d\n", bytes, err); std::exit(2); }
        return m;
    };

    // Allocate VRAM buffers (warm-start from init_tb if provided so prior-gen knowledge is NEVER thrown away!)
    std::vector<float> init_w(tot_w, 0.0f);
    std::vector<float> z_w(tot_w, 0.0f);
    std::vector<uint32_t> z_vis(tot_w, 0u);
    std::vector<float> init_sc(n_phases * 6, 0.0f);
    const float sc_seed[6] = {0.7f, 0.15f, 0.15f, 0.4f, 1.0f, 1.2f};
    if (init_tb && init_tb->loaded && init_tb->phase_stride == stride && init_tb->n_phases == static_cast<int>(n_phases)) {
        for (size_t j = 0; j < tot_w; ++j) {
            init_w[j] = static_cast<float>(init_tb->w[j]) / 16.0f;
            if (init_tb->w[j] != 0) z_vis[j] = 16u; // preserve prior-gen shrunk weights on unvisited rare states!
        }
        for (uint32_t ph = 0; ph < n_phases; ++ph)
            for (int k = 0; k < 6; ++k) init_sc[ph * 6 + k] = static_cast<float>(init_tb->scalars[ph][k]) / 16.0f;
        std::printf("  [GPU] Warm-started b=%u from champion weights (zero forgotten knowledge!)\n", sh.hdr.board_idx);
    } else {
        for (uint32_t ph = 0; ph < n_phases; ++ph)
            for (int k = 0; k < 6; ++k) init_sc[ph * 6 + k] = sc_seed[k];
    }
    std::vector<float> z_sc(n_phases * 6, 0.0f);

    cl_mem d_samples = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(ShardSampleV1) * n_samples, const_cast<ShardSampleV1*>(sh.samples.data()));
    cl_mem d_metas   = mk_buf(CL_MEM_READ_WRITE, 32ULL * n_samples);
    cl_mem d_occs    = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(OccDescCL) * occs.size(), occs.data());
    cl_mem d_visits  = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(uint32_t) * tot_w, z_vis.data());
    cl_mem d_swap    = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int32_t) * stride, swap_map.data());
    cl_mem d_perm    = mk_buf(CL_MEM_READ_ONLY, sizeof(uint32_t) * std::max<uint32_t>(1, n_train));

    cl_mem d_w       = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, init_w.data());
    cl_mem d_m1      = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, z_w.data());
    cl_mem d_m2      = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, z_w.data());
    cl_mem d_gw      = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, z_w.data());
    cl_mem d_cw      = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, z_w.data());

    cl_mem d_sc      = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * n_phases * 6, init_sc.data());
    cl_mem d_sm1     = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * n_phases * 6, z_sc.data());
    cl_mem d_sm2     = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * n_phases * 6, z_sc.data());
    cl_mem d_gsc     = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(float) * n_phases * 6, z_sc.data());

    const bool use_anchor = (l2_anchor > 0.0f && init_tb && init_tb->loaded &&
                             init_tb->phase_stride == stride && init_tb->n_phases == static_cast<int>(n_phases));
    cl_mem d_w_anchor  = use_anchor ? mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * tot_w, init_w.data()) : nullptr;
    cl_mem d_sc_anchor = use_anchor ? mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * n_phases * 6, init_sc.data()) : nullptr;

    cl_mem d_wq16    = mk_buf(CL_MEM_READ_WRITE, sizeof(int16_t) * tot_w);
    cl_mem d_scq16   = mk_buf(CL_MEM_READ_ONLY,  sizeof(int16_t) * n_phases * 7);
    cl_mem d_sse     = mk_buf(CL_MEM_READ_WRITE, sizeof(float));

    auto round_up = [](size_t n, size_t m) { return ((n + m - 1) / m) * m; };
    const size_t lsz = 256;

    // Step 1: Extract sample features + smooth phase coords + visit counts on GPU
    {
        cl.SetKernelArg(gpu.k_meta, 0, sizeof(cl_mem), &d_samples);
        cl.SetKernelArg(gpu.k_meta, 1, sizeof(cl_mem), &d_metas);
        cl.SetKernelArg(gpu.k_meta, 2, sizeof(cl_mem), &d_visits);
        cl.SetKernelArg(gpu.k_meta, 3, sizeof(cl_mem), &d_occs);
        cl.SetKernelArg(gpu.k_meta, 4, sizeof(uint32_t), &n_samples);
        cl.SetKernelArg(gpu.k_meta, 5, sizeof(uint32_t), &n_train);
        cl.SetKernelArg(gpu.k_meta, 6, sizeof(int), &n_occs);
        cl.SetKernelArg(gpu.k_meta, 7, sizeof(uint32_t), &stride);
        cl.SetKernelArg(gpu.k_meta, 8, sizeof(uint64_t), &sh.hdr.blocked);
        cl.SetKernelArg(gpu.k_meta, 9, sizeof(uint64_t), &topo.corners);
        int me = static_cast<int>(sh.hdr.max_empties);
        cl.SetKernelArg(gpu.k_meta, 10, sizeof(int), &me);
        size_t gsz = round_up(n_samples, lsz);
        cl.EnqueueNDRangeKernel(gpu.q, gpu.k_meta, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        cl.Finish(gpu.q);
    }

    // Pre-bind invariant args for training & eval kernels
    cl.SetKernelArg(gpu.k_fb, 0, sizeof(cl_mem), &d_samples);
    cl.SetKernelArg(gpu.k_fb, 1, sizeof(cl_mem), &d_metas);
    cl.SetKernelArg(gpu.k_fb, 2, sizeof(cl_mem), &d_perm);
    cl.SetKernelArg(gpu.k_fb, 3, sizeof(cl_mem), &d_w);
    cl.SetKernelArg(gpu.k_fb, 4, sizeof(cl_mem), &d_sc);
    cl.SetKernelArg(gpu.k_fb, 5, sizeof(cl_mem), &d_gw);
    cl.SetKernelArg(gpu.k_fb, 6, sizeof(cl_mem), &d_cw);
    cl.SetKernelArg(gpu.k_fb, 7, sizeof(cl_mem), &d_gsc);
    cl.SetKernelArg(gpu.k_fb, 8, sizeof(cl_mem), &d_sse);
    cl.SetKernelArg(gpu.k_fb, 9, sizeof(cl_mem), &d_occs);
    cl.SetKernelArg(gpu.k_fb, 12, sizeof(int), &n_occs);
    cl.SetKernelArg(gpu.k_fb, 13, sizeof(uint32_t), &stride);

    if (use_anchor) {
        cl.SetKernelArg(gpu.k_anchor_w, 0, sizeof(cl_mem), &d_w);
        cl.SetKernelArg(gpu.k_anchor_w, 1, sizeof(cl_mem), &d_w_anchor);
        cl.SetKernelArg(gpu.k_anchor_w, 2, sizeof(cl_mem), &d_m1);
        cl.SetKernelArg(gpu.k_anchor_w, 3, sizeof(cl_mem), &d_m2);
        cl.SetKernelArg(gpu.k_anchor_w, 4, sizeof(cl_mem), &d_gw);
        cl.SetKernelArg(gpu.k_anchor_w, 5, sizeof(cl_mem), &d_cw);
        cl.SetKernelArg(gpu.k_anchor_w, 6, sizeof(uint32_t), &stride);

        cl.SetKernelArg(gpu.k_anchor_sc, 0, sizeof(cl_mem), &d_sc);
        cl.SetKernelArg(gpu.k_anchor_sc, 1, sizeof(cl_mem), &d_sc_anchor);
        cl.SetKernelArg(gpu.k_anchor_sc, 2, sizeof(cl_mem), &d_sm1);
        cl.SetKernelArg(gpu.k_anchor_sc, 3, sizeof(cl_mem), &d_sm2);
        cl.SetKernelArg(gpu.k_anchor_sc, 4, sizeof(cl_mem), &d_gsc);
    } else {
        cl.SetKernelArg(gpu.k_adam_w, 0, sizeof(cl_mem), &d_w);
        cl.SetKernelArg(gpu.k_adam_w, 1, sizeof(cl_mem), &d_m1);
        cl.SetKernelArg(gpu.k_adam_w, 2, sizeof(cl_mem), &d_m2);
        cl.SetKernelArg(gpu.k_adam_w, 3, sizeof(cl_mem), &d_gw);
        cl.SetKernelArg(gpu.k_adam_w, 4, sizeof(cl_mem), &d_cw);
        cl.SetKernelArg(gpu.k_adam_w, 5, sizeof(uint32_t), &stride);

        cl.SetKernelArg(gpu.k_adam_sc, 0, sizeof(cl_mem), &d_sc);
        cl.SetKernelArg(gpu.k_adam_sc, 1, sizeof(cl_mem), &d_sm1);
        cl.SetKernelArg(gpu.k_adam_sc, 2, sizeof(cl_mem), &d_sm2);
        cl.SetKernelArg(gpu.k_adam_sc, 3, sizeof(cl_mem), &d_gsc);
    }

    std::vector<uint32_t> perm(n_train);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937_64 rng(20269991ULL + sh.hdr.board_idx * 10007ULL);

    const float b1 = 0.85f, b2 = 0.995f;
    float b1_pow = 1.0f, b2_pow = 1.0f;
    size_t gsz_w = round_up(tot_w, lsz);
    size_t gsz_sc = round_up(n_phases * 6, 64);
    size_t lsz_sc = 64;

    double best_val_rmse = 1e9;
    std::vector<int16_t> best_wq16(tot_w, 0);
    int16_t best_scq16[32][7]{};
    double last_train_rmse = 0.0;

    auto eval_checkpoint = [&](bool force_save) -> double {
        cl.SetKernelArg(gpu.k_anti, 0, sizeof(cl_mem), &d_w);
        cl.SetKernelArg(gpu.k_anti, 1, sizeof(cl_mem), &d_wq16);
        cl.SetKernelArg(gpu.k_anti, 2, sizeof(cl_mem), &d_visits);
        cl.SetKernelArg(gpu.k_anti, 3, sizeof(cl_mem), &d_swap);
        cl.SetKernelArg(gpu.k_anti, 4, sizeof(uint32_t), &stride);
        cl.SetKernelArg(gpu.k_anti, 5, sizeof(float), &shrink_prior);
        cl.EnqueueNDRangeKernel(gpu.q, gpu.k_anti, 1, nullptr, &gsz_w, &lsz, 0, nullptr, nullptr);

        std::vector<float> h_sc(n_phases * 6);
        cl.EnqueueReadBuffer(gpu.q, d_sc, 1, 0, sizeof(float) * h_sc.size(), h_sc.data(), 0, nullptr, nullptr);
        std::vector<int16_t> h_scq(n_phases * 7, 0);
        for (uint32_t ph = 0; ph < n_phases; ++ph) {
            for (int k = 0; k < 6; ++k)
                h_scq[ph * 7 + k] = static_cast<int16_t>(std::clamp<int>((int)std::round(h_sc[ph * 6 + k] * 16.0f), -30000, 30000));
            h_scq[ph * 7 + 6] = 0;
        }
        cl.EnqueueWriteBuffer(gpu.q, d_scq16, 1, 0, sizeof(int16_t) * h_scq.size(), h_scq.data(), 0, nullptr, nullptr);
        float zero = 0.0f;
        cl.EnqueueWriteBuffer(gpu.q, d_sse, 1, 0, sizeof(float), &zero, 0, nullptr, nullptr);

        cl.SetKernelArg(gpu.k_val, 0, sizeof(cl_mem), &d_samples);
        cl.SetKernelArg(gpu.k_val, 1, sizeof(cl_mem), &d_metas);
        cl.SetKernelArg(gpu.k_val, 2, sizeof(cl_mem), &d_wq16);
        cl.SetKernelArg(gpu.k_val, 3, sizeof(cl_mem), &d_scq16);
        cl.SetKernelArg(gpu.k_val, 4, sizeof(cl_mem), &d_sse);
        cl.SetKernelArg(gpu.k_val, 5, sizeof(cl_mem), &d_occs);
        cl.SetKernelArg(gpu.k_val, 6, sizeof(uint32_t), &n_train);
        cl.SetKernelArg(gpu.k_val, 7, sizeof(uint32_t), &n_samples);
        cl.SetKernelArg(gpu.k_val, 8, sizeof(int), &n_occs);
        cl.SetKernelArg(gpu.k_val, 9, sizeof(uint32_t), &stride);
        size_t gsz_val = round_up(std::max<uint32_t>(1, n_val), lsz);
        cl.EnqueueNDRangeKernel(gpu.q, gpu.k_val, 1, nullptr, &gsz_val, &lsz, 0, nullptr, nullptr);
        float val_sse = 0.0f;
        cl.EnqueueReadBuffer(gpu.q, d_sse, 1, 0, sizeof(float), &val_sse, 0, nullptr, nullptr);
        double vrmse = std::sqrt(static_cast<double>(val_sse) / std::max<uint32_t>(1, n_val));
        if (force_save || vrmse < best_val_rmse) {
            best_val_rmse = vrmse;
            cl.EnqueueReadBuffer(gpu.q, d_wq16, 1, 0, sizeof(int16_t) * tot_w, best_wq16.data(), 0, nullptr, nullptr);
            for (uint32_t ph = 0; ph < n_phases; ++ph)
                for (int k = 0; k < 7; ++k) best_scq16[ph][k] = h_scq[ph * 7 + k];
        }
        return vrmse;
    };

    // Step 2: Joint 16-Phase Smooth-Interpolation Mini-Batch AdamW Loop on RTX 3050!
    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(perm.begin(), perm.end(), rng);
        cl.EnqueueWriteBuffer(gpu.q, d_perm, 0, 0, sizeof(uint32_t) * n_train, perm.data(), 0, nullptr, nullptr);
        float zero = 0.0f;
        cl.EnqueueWriteBuffer(gpu.q, d_sse, 0, 0, sizeof(float), &zero, 0, nullptr, nullptr);

        float prog = static_cast<float>(ep) / static_cast<float>(std::max(1, epochs));
        float lr = lr0 * (0.08f + 0.92f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));

        for (uint32_t boff = 0; boff < n_train; boff += static_cast<uint32_t>(batch_size)) {
            uint32_t bsz = std::min<uint32_t>(static_cast<uint32_t>(batch_size), n_train - boff);
            b1_pow *= b1;
            b2_pow *= b2;
            float inv_bc1 = 1.0f / (1.0f - b1_pow);
            float inv_bc2 = 1.0f / (1.0f - b2_pow);

            cl.SetKernelArg(gpu.k_fb, 10, sizeof(uint32_t), &boff);
            cl.SetKernelArg(gpu.k_fb, 11, sizeof(uint32_t), &bsz);
            size_t gsz_b = round_up(bsz, lsz);
            cl.EnqueueNDRangeKernel(gpu.q, gpu.k_fb, 1, nullptr, &gsz_b, &lsz, 0, nullptr, nullptr);

            float sc_norm = 1.0f / std::sqrt(static_cast<float>(bsz) * 2.0f + 1.0f);
            if (use_anchor) {
                cl.SetKernelArg(gpu.k_anchor_w, 7, sizeof(float), &lr);
                cl.SetKernelArg(gpu.k_anchor_w, 8, sizeof(float), &l2_anchor);
                cl.SetKernelArg(gpu.k_anchor_w, 9, sizeof(float), &lambda_tv);
                cl.SetKernelArg(gpu.k_anchor_w, 10, sizeof(float), &b1);
                cl.SetKernelArg(gpu.k_anchor_w, 11, sizeof(float), &b2);
                cl.SetKernelArg(gpu.k_anchor_w, 12, sizeof(float), &inv_bc1);
                cl.SetKernelArg(gpu.k_anchor_w, 13, sizeof(float), &inv_bc2);
                cl.EnqueueNDRangeKernel(gpu.q, gpu.k_anchor_w, 1, nullptr, &gsz_w, &lsz, 0, nullptr, nullptr);

                cl.SetKernelArg(gpu.k_anchor_sc, 5, sizeof(float), &sc_norm);
                cl.SetKernelArg(gpu.k_anchor_sc, 6, sizeof(float), &lr);
                cl.SetKernelArg(gpu.k_anchor_sc, 7, sizeof(float), &l2_anchor);
                cl.SetKernelArg(gpu.k_anchor_sc, 8, sizeof(float), &lambda_tv);
                cl.SetKernelArg(gpu.k_anchor_sc, 9, sizeof(float), &b1);
                cl.SetKernelArg(gpu.k_anchor_sc, 10, sizeof(float), &b2);
                cl.SetKernelArg(gpu.k_anchor_sc, 11, sizeof(float), &inv_bc1);
                cl.SetKernelArg(gpu.k_anchor_sc, 12, sizeof(float), &inv_bc2);
                cl.EnqueueNDRangeKernel(gpu.q, gpu.k_anchor_sc, 1, nullptr, &gsz_sc, &lsz_sc, 0, nullptr, nullptr);
            } else {
                cl.SetKernelArg(gpu.k_adam_w, 6, sizeof(float), &lr);
                cl.SetKernelArg(gpu.k_adam_w, 7, sizeof(float), &ridge);
                cl.SetKernelArg(gpu.k_adam_w, 8, sizeof(float), &lambda_tv);
                cl.SetKernelArg(gpu.k_adam_w, 9, sizeof(float), &b1);
                cl.SetKernelArg(gpu.k_adam_w, 10, sizeof(float), &b2);
                cl.SetKernelArg(gpu.k_adam_w, 11, sizeof(float), &inv_bc1);
                cl.SetKernelArg(gpu.k_adam_w, 12, sizeof(float), &inv_bc2);
                cl.EnqueueNDRangeKernel(gpu.q, gpu.k_adam_w, 1, nullptr, &gsz_w, &lsz, 0, nullptr, nullptr);

                cl.SetKernelArg(gpu.k_adam_sc, 4, sizeof(float), &sc_norm);
                cl.SetKernelArg(gpu.k_adam_sc, 5, sizeof(float), &lr);
                cl.SetKernelArg(gpu.k_adam_sc, 6, sizeof(float), &ridge);
                cl.SetKernelArg(gpu.k_adam_sc, 7, sizeof(float), &lambda_tv);
                cl.SetKernelArg(gpu.k_adam_sc, 8, sizeof(float), &b1);
                cl.SetKernelArg(gpu.k_adam_sc, 9, sizeof(float), &b2);
                cl.SetKernelArg(gpu.k_adam_sc, 10, sizeof(float), &inv_bc1);
                cl.SetKernelArg(gpu.k_adam_sc, 11, sizeof(float), &inv_bc2);
                cl.EnqueueNDRangeKernel(gpu.q, gpu.k_adam_sc, 1, nullptr, &gsz_sc, &lsz_sc, 0, nullptr, nullptr);
            }
        }

        float tr_sse = 0.0f;
        cl.EnqueueReadBuffer(gpu.q, d_sse, 1, 0, sizeof(float), &tr_sse, 0, nullptr, nullptr);
        last_train_rmse = std::sqrt(static_cast<double>(tr_sse) / std::max<uint32_t>(1, n_train));
        double vrmse = eval_checkpoint(best_val_rmse > 1e8);
        if ((ep + 1) % 3 == 0 || ep + 1 == epochs || vrmse <= best_val_rmse + 1e-9) {
            std::printf("    [GPU b=%u ep=%2d/%2d] lr=%.4f train_RMSE=%.3f val_RMSE=%.3f (best=%.3f)\n",
                        sh.hdr.board_idx, ep + 1, epochs, lr, last_train_rmse, vrmse, best_val_rmse);
            std::fflush(stdout);
        }
    }

    tb.w = std::move(best_wq16);
    for (uint32_t ph = 0; ph < n_phases; ++ph)
        for (int k = 0; k < 7; ++k) tb.scalars[ph][k] = best_scq16[ph][k];
    tb.build_pext_luts();
    tb.loaded = true;

    cl.ReleaseMemObject(d_samples); cl.ReleaseMemObject(d_metas); cl.ReleaseMemObject(d_occs);
    cl.ReleaseMemObject(d_visits);  cl.ReleaseMemObject(d_swap);  cl.ReleaseMemObject(d_perm);
    cl.ReleaseMemObject(d_w);       cl.ReleaseMemObject(d_m1);    cl.ReleaseMemObject(d_m2);
    cl.ReleaseMemObject(d_gw);      cl.ReleaseMemObject(d_cw);
    cl.ReleaseMemObject(d_sc);      cl.ReleaseMemObject(d_sm1);   cl.ReleaseMemObject(d_sm2);
    if (d_w_anchor) cl.ReleaseMemObject(d_w_anchor);
    if (d_sc_anchor) cl.ReleaseMemObject(d_sc_anchor);
    cl.ReleaseMemObject(d_gsc);     cl.ReleaseMemObject(d_wq16);  cl.ReleaseMemObject(d_scq16);
    cl.ReleaseMemObject(d_sse);

    out_train_rmse = last_train_rmse;
    out_val_rmse = best_val_rmse;
    double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("  [GPU DONE b=%u] samples=%u (x2=%u) | gpu_time=%.2fs | train_RMSE=%.3f best_val_RMSE=%.3f\n",
                sh.hdr.board_idx, n_samples, n_samples * 2, sec, out_train_rmse, out_val_rmse);
    return true;
}

// Fast unseen H2H gate (160g/board at equal D8+EX16) when --gate <ref> is supplied
struct Op { uint64_t b, w; int side; };
static std::vector<Op> gen_ops_gate(uint64_t blk, int n_pairs, uint64_t seed) {
    std::vector<Op> ops; std::mt19937_64 rng(seed);
    while ((int)ops.size() < n_pairs) {
        uint64_t b = (1ULL << 28) | (1ULL << 35), w = (1ULL << 27) | (1ULL << 36);
        int s = BLACK; bool ok = true;
        for (int p = 0; p < 4; ++p) {
            uint64_t me = s == BLACK ? b : w, op = s == BLACK ? w : b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm]; uint64_t fl = compute_flips_bb(me, op, sq);
            if (s == BLACK) { b |= (1ULL << sq) | fl; w ^= fl; } else { w |= (1ULL << sq) | fl; b ^= fl; }
            s = -s;
        }
        if (ok) ops.push_back({b, w, s});
    }
    return ops;
}
static int pick_d_gate(Worker& w, uint64_t me, uint64_t opp, const Topology& topo, const PatternEvalBank* ev) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) return ctz64(lm);
    tl_pat_bank = ev; tl_enable_mpc = false;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= 16);
    int d = exact ? emp : std::min(8, emp - 1);
    std::atomic<bool> ab{false}; w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    int best_sq = ms[0], best_sc = -INF - 1, a = exact ? -64 : -INF, b = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -b, -a, exact, topo, ab, false, true);
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > a) a = sc;
    }
    return best_sq;
}
static double run_gate_h2h(const char* name, uint64_t blk, const PatternEvalBank* eA, const PatternEvalBank* eB, uint64_t seed) {
    auto ops = gen_ops_gate(blk, 80, seed);
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0}; std::atomic<long long> sd{0};
    int tot = (int)ops.size() * 2;
    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back([&]() {
        Worker wA, wB;
        while (true) {
            int idx = next.fetch_add(1, std::memory_order_relaxed); if (idx >= tot) break;
            const Op& op = ops[idx / 2]; int ac = (idx & 1) ? WHITE : BLACK;
            uint64_t b = op.b, wh = op.w; int s = op.side;
            for (int ply = 0; ply < 72; ++ply) {
                uint64_t me = s == BLACK ? b : wh, o = s == BLACK ? wh : b;
                uint64_t lm = legal_moves_bb(me, o, blk);
                if (!lm) { if (!legal_moves_bb(o, me, blk)) break; s = -s; continue; }
                int sq = (s == ac) ? pick_d_gate(wA, me, o, topo, eA) : pick_d_gate(wB, me, o, topo, eB);
                uint64_t fl = compute_flips_bb(me, o, sq);
                if (s == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; } else { wh |= (1ULL << sq) | fl; b ^= fl; }
                s = -s;
            }
            int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
            if (diff > 0) W++; else if (diff < 0) L++; else D++;
            sd += diff;
        }
    });
    for (auto& th : ths) th.join();
    double p = (W + 0.5 * D) / (double)tot;
    double elo = -400.0 * std::log10(1.0 / std::clamp(p, 0.002, 0.998) - 1.0);
    std::printf("  %-12s cand vs ref (160g D8+EX16): %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+5.2f\n",
                name, W.load(), D.load(), L.load(), 100.0 * p, elo, (double)sd.load() / tot);
    return 100.0 * p;
}

static bool file_exists_quick(const std::string& p) {
    if (p.empty()) return false;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

static bool run_gpu_selfplay_shard(GpuEnv& gpu, const TrainedBoardEval& tb, int board_idx,
                                   uint32_t max_games, int search_depth, uint64_t seed,
                                   const std::string& out_shard_path, const std::string& stop_file = "") {
    auto t0 = Clock::now();
    Topology topo = Topology::build(tb.blocked);
    std::vector<OccDescCL> occs;
    std::vector<int16_t> wp_s2;
    build_gpu_folded_inference(tb, occs, wp_s2);
    const int n_occs = static_cast<int>(occs.size());
    std::vector<int16_t> h_scq(tb.n_phases * 7, 0);
    for (int ph = 0; ph < tb.n_phases; ++ph)
        for (int k = 0; k < 7; ++k) h_scq[ph * 7 + k] = tb.scalars[ph][k];

    auto& cl = gpu.cl;
    cl_int err = 0;
    const uint32_t chunk_games = (search_depth >= 3) ? 512u : 1024u;
    const uint32_t chunk_cap = chunk_games * 56u;

    cl_mem d_wq    = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * wp_s2.size(), wp_s2.data(), &err);
    cl_mem d_scq   = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * h_scq.size(), h_scq.data(), &err);
    cl_mem d_occs  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(OccDescCL) * occs.size(), occs.data(), &err);
    cl_mem d_out   = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE, sizeof(ShardSampleV1) * chunk_cap, nullptr, &err);
    cl_mem d_cnt   = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), nullptr, &err);
    cl_mem d_lvs   = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), nullptr, &err);
    if (!d_wq || !d_scq || !d_occs || !d_out || !d_cnt || !d_lvs) {
        std::printf("[GPU-SP] buffer alloc failed\n"); return false;
    }

    std::vector<ShardSampleV1> all_samples;
    all_samples.reserve(static_cast<size_t>(std::min<uint32_t>(max_games, 65536u)) * 44);
    std::vector<ShardSampleV1> chunk_buf(chunk_cap);
    uint64_t sum_leaves = 0;
    uint32_t played_games = 0;
    const size_t lsz = 64;

    // Continuous zero-idle loop: keeps pumping D3_GPU chunks until stop_file appears (CPU done!) or max_games hit!
    for (uint32_t done = 0; done < max_games; done += chunk_games) {
        if (done > 0 && file_exists_quick(stop_file)) break;
        uint32_t cg = std::min(chunk_games, max_games - done);
        uint32_t zero = 0;
        cl.EnqueueWriteBuffer(gpu.q, d_cnt, 1, 0, sizeof(uint32_t), &zero, 0, nullptr, nullptr);
        cl.EnqueueWriteBuffer(gpu.q, d_lvs, 1, 0, sizeof(uint32_t), &zero, 0, nullptr, nullptr);

        uint64_t cseed = seed + static_cast<uint64_t>(done) * 1000003ULL;
        uint32_t stride = tb.phase_stride;
        int me = tb.max_empties;
        cl.SetKernelArg(gpu.k_sp_d2, 0, sizeof(cl_mem), &d_out);
        cl.SetKernelArg(gpu.k_sp_d2, 1, sizeof(cl_mem), &d_cnt);
        cl.SetKernelArg(gpu.k_sp_d2, 2, sizeof(cl_mem), &d_lvs);
        cl.SetKernelArg(gpu.k_sp_d2, 3, sizeof(cl_mem), &d_wq);
        cl.SetKernelArg(gpu.k_sp_d2, 4, sizeof(cl_mem), &d_scq);
        cl.SetKernelArg(gpu.k_sp_d2, 5, sizeof(cl_mem), &d_occs);
        cl.SetKernelArg(gpu.k_sp_d2, 6, sizeof(uint32_t), &cg);
        cl.SetKernelArg(gpu.k_sp_d2, 7, sizeof(uint32_t), &chunk_cap);
        cl.SetKernelArg(gpu.k_sp_d2, 8, sizeof(uint64_t), &cseed);
        cl.SetKernelArg(gpu.k_sp_d2, 9, sizeof(int), &n_occs);
        cl.SetKernelArg(gpu.k_sp_d2, 10, sizeof(uint32_t), &stride);
        cl.SetKernelArg(gpu.k_sp_d2, 11, sizeof(uint64_t), &tb.blocked);
        cl.SetKernelArg(gpu.k_sp_d2, 12, sizeof(uint64_t), &topo.corners);
        cl.SetKernelArg(gpu.k_sp_d2, 13, sizeof(int), &me);
        cl.SetKernelArg(gpu.k_sp_d2, 14, sizeof(int), &search_depth);

        size_t gsz = ((cg + lsz - 1) / lsz) * lsz;
        cl_int kerr = cl.EnqueueNDRangeKernel(gpu.q, gpu.k_sp_d2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        if (kerr != CL_SUCCESS) { std::printf("[GPU-SP] kernel err=%d\n", kerr); return false; }
        uint32_t got = 0, lvs = 0;
        cl.EnqueueReadBuffer(gpu.q, d_cnt, 1, 0, sizeof(uint32_t), &got, 0, nullptr, nullptr);
        cl.EnqueueReadBuffer(gpu.q, d_lvs, 1, 0, sizeof(uint32_t), &lvs, 0, nullptr, nullptr);
        got = std::min(got, chunk_cap);
        sum_leaves += lvs;
        played_games += cg;
        if (got > 0) {
            cl.EnqueueReadBuffer(gpu.q, d_out, 1, 0, sizeof(ShardSampleV1) * got, chunk_buf.data(), 0, nullptr, nullptr);
            all_samples.insert(all_samples.end(), chunk_buf.begin(), chunk_buf.begin() + got);
        }
    }

    cl.ReleaseMemObject(d_wq); cl.ReleaseMemObject(d_scq); cl.ReleaseMemObject(d_occs);
    cl.ReleaseMemObject(d_out); cl.ReleaseMemObject(d_cnt); cl.ReleaseMemObject(d_lvs);

    // Save SHRD v1 atomically
    std::string tmp = out_shard_path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { std::printf("ERROR writing %s\n", tmp.c_str()); return false; }
    ShardHeaderV1 hdr{};
    std::memcpy(hdr.magic, "SHRD", 4);
    hdr.version = 1;
    hdr.board_idx = static_cast<uint32_t>(board_idx);
    hdr.max_empties = static_cast<uint32_t>(tb.max_empties);
    hdr.blocked = tb.blocked;
    hdr.n_pats = static_cast<uint32_t>(tb.n_pats);
    hdr.n_phases = static_cast<uint32_t>(tb.n_phases);
    hdr.phase_stride = tb.phase_stride;
    hdr.n_samples = static_cast<uint32_t>(all_samples.size());
    std::fwrite(&hdr, sizeof(hdr), 1, f);
    for (int p = 0; p < tb.n_pats; ++p) {
        ShardPatDescV1 pd{};
        pd.len = tb.pat_len[p]; pd.n_syms = tb.n_syms[p];
        std::memcpy(pd.sq, tb.sq[p], sizeof(pd.sq));
        std::fwrite(&pd, sizeof(pd), 1, f);
    }
    if (!all_samples.empty()) std::fwrite(all_samples.data(), sizeof(ShardSampleV1), all_samples.size(), f);
    std::fclose(f);
    std::remove(out_shard_path.c_str());
    std::rename(tmp.c_str(), out_shard_path.c_str());

    double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("  [GPU-SELFPLAY b=%d D%d_GPU] %u games -> %zu samples | %.2fs (%.0f games/s, %.2fM leaf-evals/s) -> %s\n",
                board_idx, search_depth, played_games, all_samples.size(), sec,
                played_games / std::max(0.01, sec), (sum_leaves / 1e6) / std::max(0.01, sec), out_shard_path.c_str());
    return true;
}

static bool run_gpu_match_arena(GpuEnv& gpu, const PatternEvalBank& mA, const PatternEvalBank& mB,
                                uint32_t pairs_per_board, int depth, uint64_t seed) {
    const char* nm[3] = {"4-Hole", "Octagon-12", "Cross-16"};
    auto& cl = gpu.cl;
    cl_int err = 0;
    std::printf("=== GPU MASSIVE PARALLEL ARENA (D%d_GPU, %u games/board = %u total) ===\n",
                depth, pairs_per_board * 2u, pairs_per_board * 6u);
    uint64_t totW = 0, totD = 0, totL = 0;
    int64_t totDisc = 0;
    auto t_all = Clock::now();
    for (int bi = 0; bi < 3; ++bi) {
        const auto& tA = mA.boards[bi];
        const auto& tB = mB.boards[bi];
        Topology topo = Topology::build(tA.blocked);
        std::vector<OccDescCL> occs, occs_b;
        std::vector<int16_t> wpA, wpB;
        build_gpu_folded_inference(tA, occs, wpA);
        build_gpu_folded_inference(tB, occs_b, wpB);
        int n_occs = static_cast<int>(occs.size());
        std::vector<int16_t> scA(tA.n_phases * 7, 0), scB(tB.n_phases * 7, 0);
        for (int ph = 0; ph < tA.n_phases; ++ph)
            for (int k = 0; k < 7; ++k) { scA[ph*7+k] = tA.scalars[ph][k]; scB[ph*7+k] = tB.scalars[ph][k]; }

        cl_mem d_wA  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * wpA.size(), wpA.data(), &err);
        cl_mem d_scA = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * scA.size(), scA.data(), &err);
        cl_mem d_wB  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * wpB.size(), wpB.data(), &err);
        cl_mem d_scB = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * scB.size(), scB.data(), &err);
        cl_mem d_occ = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(OccDescCL) * occs.size(), occs.data(), &err);
        uint32_t st_init[4] = {0, 0, 0, 0}, z0 = 0;
        cl_mem d_st  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(st_init), st_init, &err);
        cl_mem d_lvs = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(uint32_t), &z0, &err);

        auto tb0 = Clock::now();
        uint32_t chunk_p = (depth >= 3) ? 256u : 512u;
        const size_t lsz = 64;
        uint64_t lvs_sum = 0;
        for (uint32_t done = 0; done < pairs_per_board; done += chunk_p) {
            uint32_t cp = std::min(chunk_p, pairs_per_board - done);
            uint32_t zl = 0; cl.EnqueueWriteBuffer(gpu.q, d_lvs, 1, 0, sizeof(uint32_t), &zl, 0, nullptr, nullptr);
            uint64_t cseed = seed + bi * 100000ULL + done * 1009ULL;
            uint32_t stride = tA.phase_stride; int me = tA.max_empties;
            cl.SetKernelArg(gpu.k_match_d3, 0, sizeof(cl_mem), &d_st);
            cl.SetKernelArg(gpu.k_match_d3, 1, sizeof(cl_mem), &d_lvs);
            cl.SetKernelArg(gpu.k_match_d3, 2, sizeof(cl_mem), &d_wA);
            cl.SetKernelArg(gpu.k_match_d3, 3, sizeof(cl_mem), &d_scA);
            cl.SetKernelArg(gpu.k_match_d3, 4, sizeof(cl_mem), &d_wB);
            cl.SetKernelArg(gpu.k_match_d3, 5, sizeof(cl_mem), &d_scB);
            cl.SetKernelArg(gpu.k_match_d3, 6, sizeof(cl_mem), &d_occ);
            cl.SetKernelArg(gpu.k_match_d3, 7, sizeof(uint32_t), &cp);
            cl.SetKernelArg(gpu.k_match_d3, 8, sizeof(uint64_t), &cseed);
            cl.SetKernelArg(gpu.k_match_d3, 9, sizeof(int), &n_occs);
            cl.SetKernelArg(gpu.k_match_d3, 10, sizeof(uint32_t), &stride);
            cl.SetKernelArg(gpu.k_match_d3, 11, sizeof(uint64_t), &tA.blocked);
            cl.SetKernelArg(gpu.k_match_d3, 12, sizeof(uint64_t), &topo.corners);
            cl.SetKernelArg(gpu.k_match_d3, 13, sizeof(int), &me);
            cl.SetKernelArg(gpu.k_match_d3, 14, sizeof(int), &depth);
            size_t gsz = ((cp * 2u + lsz - 1) / lsz) * lsz;
            cl.EnqueueNDRangeKernel(gpu.q, gpu.k_match_d3, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            uint32_t lvs = 0; cl.EnqueueReadBuffer(gpu.q, d_lvs, 1, 0, sizeof(uint32_t), &lvs, 0, nullptr, nullptr);
            lvs_sum += lvs;
        }
        uint32_t st[4]{};
        cl.EnqueueReadBuffer(gpu.q, d_st, 1, 0, sizeof(st), st, 0, nullptr, nullptr);
        double sec = std::chrono::duration<double>(Clock::now() - tb0).count();
        int32_t dsum = static_cast<int32_t>(st[3]);
        uint32_t ng = st[0] + st[1] + st[2];
        double p = ng ? (st[0] + 0.5 * st[1]) / ng : 0.5;
        double elo = -400.0 * std::log10(1.0 / std::clamp(p, 0.002, 0.998) - 1.0);
        std::printf("  %-11s | %4uW-%3uD-%4uL (%5.1f%%, %+6.1f Elo) avg=%+5.2f | %.2fs (%.0f g/s, %.2fM eval/s)\n",
                    nm[bi], st[0], st[1], st[2], 100.0 * p, elo, ng ? (double)dsum / ng : 0.0,
                    sec, ng / std::max(0.01, sec), (lvs_sum / 1e6) / std::max(0.01, sec));
        totW += st[0]; totD += st[1]; totL += st[2]; totDisc += dsum;
        cl.ReleaseMemObject(d_wA); cl.ReleaseMemObject(d_scA); cl.ReleaseMemObject(d_wB); cl.ReleaseMemObject(d_scB);
        cl.ReleaseMemObject(d_occ); cl.ReleaseMemObject(d_st); cl.ReleaseMemObject(d_lvs);
    }
    uint64_t tn = totW + totD + totL;
    double tp = tn ? (totW + 0.5 * totD) / tn : 0.5;
    double telo = -400.0 * std::log10(1.0 / std::clamp(tp, 0.002, 0.998) - 1.0);
    std::printf("  GPU ARENA TOTAL (%llug, %.2fs): %lluW-%lluD-%lluL (%5.1f%%, %+6.1f Elo) avg=%+5.2f\n",
                (unsigned long long)tn, std::chrono::duration<double>(Clock::now() - t_all).count(),
                (unsigned long long)totW, (unsigned long long)totD, (unsigned long long)totL,
                100.0 * tp, telo, tn ? (double)totDisc / tn : 0.0);
    return true;
}

// Exact Linear Model Soup (Wortsman et al. / SWA): since OTHE v5 is linear in w,
// w_soup = (1 - alpha) * w_champ + alpha * w_cand strictly preserves 100% color antisymmetry
// while combining ALL training data from both generations at ZERO inference overhead!
static TrainedBoardEval blend_board_soup(const TrainedBoardEval& champ, const TrainedBoardEval& cand, float alpha) {
    TrainedBoardEval out = champ;
    if (champ.phase_stride != cand.phase_stride || champ.n_phases != cand.n_phases) return (alpha >= 0.5f) ? cand : champ;
    const float b = 1.0f - alpha;
    for (int ph = 0; ph < out.n_phases; ++ph) {
        for (int k = 0; k < 6; ++k) {
            float v = b * static_cast<float>(champ.scalars[ph][k]) + alpha * static_cast<float>(cand.scalars[ph][k]);
            out.scalars[ph][k] = static_cast<int16_t>(std::clamp<int>((int)std::round(v), -30000, 30000));
        }
        out.scalars[ph][6] = 0;
    }
    const size_t n = out.w.size();
    for (size_t j = 0; j < n; ++j) {
        float v = b * static_cast<float>(champ.w[j]) + alpha * static_cast<float>(cand.w[j]);
        out.w[j] = static_cast<int16_t>(std::clamp<int>((int)std::round(v), -30000, 30000));
    }
    out.build_pext_luts();
    return out;
}

static double run_gpu_match_single_board(GpuEnv& gpu, const TrainedBoardEval& tA, const TrainedBoardEval& tB,
                                         uint32_t pairs, int depth, uint64_t seed) {
    auto& cl = gpu.cl;
    cl_int err = 0;
    Topology topo = Topology::build(tA.blocked);
    std::vector<OccDescCL> occs, occs_b;
    std::vector<int16_t> wpA, wpB;
    build_gpu_folded_inference(tA, occs, wpA);
    build_gpu_folded_inference(tB, occs_b, wpB);
    int n_occs = static_cast<int>(occs.size());
    std::vector<int16_t> scA(tA.n_phases * 7, 0), scB(tB.n_phases * 7, 0);
    for (int ph = 0; ph < tA.n_phases; ++ph)
        for (int k = 0; k < 7; ++k) { scA[ph*7+k] = tA.scalars[ph][k]; scB[ph*7+k] = tB.scalars[ph][k]; }

    cl_mem d_wA  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * wpA.size(), wpA.data(), &err);
    cl_mem d_scA = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * scA.size(), scA.data(), &err);
    cl_mem d_wB  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * wpB.size(), wpB.data(), &err);
    cl_mem d_scB = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int16_t) * scB.size(), scB.data(), &err);
    cl_mem d_occ = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(OccDescCL) * occs.size(), occs.data(), &err);
    uint32_t st_init[4] = {0, 0, 0, 0}, z0 = 0;
    cl_mem d_st  = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(st_init), st_init, &err);
    cl_mem d_lvs = cl.CreateBuffer(gpu.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(uint32_t), &z0, &err);

    uint32_t chunk_p = (depth >= 3) ? 256u : 512u;
    const size_t lsz = 64;
    for (uint32_t done = 0; done < pairs; done += chunk_p) {
        uint32_t cp = std::min(chunk_p, pairs - done);
        uint64_t cseed = seed + done * 1009ULL;
        uint32_t stride = tA.phase_stride; int me = tA.max_empties;
        cl.SetKernelArg(gpu.k_match_d3, 0, sizeof(cl_mem), &d_st);
        cl.SetKernelArg(gpu.k_match_d3, 1, sizeof(cl_mem), &d_lvs);
        cl.SetKernelArg(gpu.k_match_d3, 2, sizeof(cl_mem), &d_wA);
        cl.SetKernelArg(gpu.k_match_d3, 3, sizeof(cl_mem), &d_scA);
        cl.SetKernelArg(gpu.k_match_d3, 4, sizeof(cl_mem), &d_wB);
        cl.SetKernelArg(gpu.k_match_d3, 5, sizeof(cl_mem), &d_scB);
        cl.SetKernelArg(gpu.k_match_d3, 6, sizeof(cl_mem), &d_occ);
        cl.SetKernelArg(gpu.k_match_d3, 7, sizeof(uint32_t), &cp);
        cl.SetKernelArg(gpu.k_match_d3, 8, sizeof(uint64_t), &cseed);
        cl.SetKernelArg(gpu.k_match_d3, 9, sizeof(int), &n_occs);
        cl.SetKernelArg(gpu.k_match_d3, 10, sizeof(uint32_t), &stride);
        cl.SetKernelArg(gpu.k_match_d3, 11, sizeof(uint64_t), &tA.blocked);
        cl.SetKernelArg(gpu.k_match_d3, 12, sizeof(uint64_t), &topo.corners);
        cl.SetKernelArg(gpu.k_match_d3, 13, sizeof(int), &me);
        cl.SetKernelArg(gpu.k_match_d3, 14, sizeof(int), &depth);
        size_t gsz = ((cp * 2u + lsz - 1) / lsz) * lsz;
        cl.EnqueueNDRangeKernel(gpu.q, gpu.k_match_d3, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        cl.Finish(gpu.q);
    }
    uint32_t st[4]{};
    cl.EnqueueReadBuffer(gpu.q, d_st, 1, 0, sizeof(st), st, 0, nullptr, nullptr);
    cl.ReleaseMemObject(d_wA); cl.ReleaseMemObject(d_scA); cl.ReleaseMemObject(d_wB); cl.ReleaseMemObject(d_scB);
    cl.ReleaseMemObject(d_occ); cl.ReleaseMemObject(d_st); cl.ReleaseMemObject(d_lvs);
    uint32_t ng = st[0] + st[1] + st[2];
    return ng ? 100.0 * (st[0] + 0.5 * st[1]) / ng : 50.0;
}

static void parse_replay_arg(const std::string& spec, std::string& path, float& wt) {
    size_t pos = spec.rfind(':');
    // Ignore Windows drive colon (e.g., C:\...)
    if (pos != std::string::npos && pos > 1) {
        path = spec.substr(0, pos);
        wt = static_cast<float>(std::atof(spec.substr(pos + 1).c_str()));
        if (wt <= 0.0f) wt = 0.35f;
    } else {
        path = spec;
        wt = 0.35f;
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string kernel_path = "pipeline/kernels/ntuple_train_v5.cl";
    std::string shard_path, out_board_path;
    std::vector<std::string> replay_specs;
    std::string shards_dir, replay_dir_spec, out_model_path, gate_ref, init_model_path;
    std::string merge_cand, merge_champ;
    bool use_soup_merge = false;
    std::string sp_model_path, sp_out_shard, sp_stop_file;
    std::string match_a, match_b;
    uint32_t match_pairs = 512;
    int sp_board = -1, sp_depth = 3;
    uint32_t sp_games = 16384;
    std::vector<std::string> assemble_files;
    int epochs = 20, batch_size = 8192;
    float lr0 = 0.032f, ridge = 0.0028f, lambda_tv = 0.0055f, shrink_prior = 4.0f, l2_anchor = 0.0f;
    double merge_min_pct = 51.0;
    uint64_t seed_off = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--kernel" && i + 1 < argc) kernel_path = argv[++i];
        else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--out-board" && i + 1 < argc) out_board_path = argv[++i];
        else if (a == "--replay" && i + 1 < argc) replay_specs.push_back(argv[++i]);
        else if (a == "--shards" && i + 1 < argc) shards_dir = argv[++i];
        else if (a == "--replay-dir" && i + 1 < argc) replay_dir_spec = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_model_path = argv[++i];
        else if (a == "--init-model" && i + 1 < argc) init_model_path = argv[++i];
        else if (a == "--gate" && i + 1 < argc) gate_ref = argv[++i];
        else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_size = std::atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr0 = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--ridge" && i + 1 < argc) ridge = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--tv" && i + 1 < argc) lambda_tv = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--shrink" && i + 1 < argc) shrink_prior = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--l2-anchor" && i + 1 < argc) l2_anchor = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--min-pct" && i + 1 < argc) merge_min_pct = std::atof(argv[++i]);
        else if (a == "--seed-off" && i + 1 < argc) seed_off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--gpu-depth" && i + 1 < argc) sp_depth = std::atoi(argv[++i]);
        else if (a == "--until-stop" && i + 1 < argc) sp_stop_file = argv[++i];
        else if (a == "--gpu-match" && i + 3 < argc) {
            match_a = argv[i + 1];
            match_b = argv[i + 2];
            match_pairs = static_cast<uint32_t>(std::atoi(argv[i + 3]));
            i += 3;
        }
        else if (a == "--gpu-selfplay" && i + 4 < argc) {
            sp_model_path = argv[i + 1];
            sp_board = std::atoi(argv[i + 2]);
            sp_games = static_cast<uint32_t>(std::atoi(argv[i + 3]));
            sp_out_shard = argv[i + 4];
            i += 4;
        }
        else if (a == "--soup-merge" && i + 2 < argc) {
            merge_cand = argv[i + 1];
            merge_champ = argv[i + 2];
            use_soup_merge = true;
            i += 2;
        }
        else if (a == "--merge-best" && i + 2 < argc) {
            merge_cand = argv[i + 1];
            merge_champ = argv[i + 2];
            i += 2;
        }
        else if (a == "--assemble" && i + 3 < argc) {
            assemble_files = {argv[i + 1], argv[i + 2], argv[i + 3]};
            i += 3;
        }
    }

    // Mode 0: Linear Model Soup + Per-Board Cherry-Pick Merge (ZERO wasted generations!)
    // Screens alpha in {0.20, 0.35, 0.55, 0.80, 1.00} on RTX 3050 GPU (1024 D3_GPU games each in ~1.5s!),
    // then verifies best alpha* per board on 160 unseen CPU D8+EX16 games!
    if (!merge_cand.empty() && !merge_champ.empty()) {
        if (out_model_path.empty()) { std::printf("Missing --out\n"); return 2; }
        PatternEvalBank cand, champ, merged;
        if (cand.load(merge_cand.c_str()) != 3 || champ.load(merge_champ.c_str()) != 3) {
            std::printf("FAIL load merge inputs %s / %s\n", merge_cand.c_str(), merge_champ.c_str());
            return 3;
        }
        const char* nm[3] = {"4-Hole", "Octagon-12", "Cross-16"};
        int promoted_cnt = 0;
        if (use_soup_merge) {
            GpuEnv gpu;
            bool has_gpu = gpu.init(kernel_path);
            const float alphas[5] = {0.20f, 0.35f, 0.55f, 0.80f, 1.00f};
            std::printf("=== GPU-SCREENED LINEAR MODEL SOUP MERGE (min CPU D8+EX16 >= %.1f%%) ===\n", merge_min_pct);
            for (int bi = 0; bi < 3; ++bi) {
                float best_alpha = 1.0f;
                if (has_gpu) {
                    double best_g = -1.0;
                    std::printf("  [%s GPU-D3 soup sweep 1024g/alpha]:", nm[bi]);
                    for (float al : alphas) {
                        TrainedBoardEval sb = blend_board_soup(champ.boards[bi], cand.boards[bi], al);
                        double gpct = run_gpu_match_single_board(gpu, sb, champ.boards[bi], 512, 3,
                                                                 202699000ULL + seed_off * 10000ULL + bi * 1000ULL);
                        std::printf(" a=%.2f:%.1f%%", al, gpct);
                        if (gpct > best_g) { best_g = gpct; best_alpha = al; }
                    }
                    std::printf(" -> pick a*=%.2f\n", best_alpha);
                    std::fflush(stdout);
                } else {
                    best_alpha = 0.40f;
                }
                PatternEvalBank soup_bank;
                for (int k = 0; k < 3; ++k) soup_bank.boards[k] = champ.boards[k];
                soup_bank.boards[bi] = blend_board_soup(champ.boards[bi], cand.boards[bi], best_alpha);
                soup_bank.ready.store(true);
                double pct = run_gate_h2h(nm[bi], champ.boards[bi].blocked, &soup_bank, &champ,
                                          9770000ULL + seed_off * 10000ULL + bi * 1000ULL);
                if (pct >= merge_min_pct) {
                    merged.boards[bi] = soup_bank.boards[bi];
                    ++promoted_cnt;
                    std::printf("    >>> %-10s: PROMOTED SOUP(a=%.2f) (CPU D8+EX16 %.1f%% >= %.1f%%)\n",
                                nm[bi], best_alpha, pct, merge_min_pct);
                } else if (best_alpha != 0.35f) {
                    // Fallback check conservative a=0.35 on CPU before ever discarding!
                    soup_bank.boards[bi] = blend_board_soup(champ.boards[bi], cand.boards[bi], 0.35f);
                    double pct2 = run_gate_h2h(nm[bi], champ.boards[bi].blocked, &soup_bank, &champ,
                                               9770000ULL + seed_off * 10000ULL + bi * 1000ULL);
                    if (pct2 >= merge_min_pct) {
                        merged.boards[bi] = soup_bank.boards[bi];
                        ++promoted_cnt;
                        std::printf("    >>> %-10s: PROMOTED SOUP(a=0.35) (CPU D8+EX16 %.1f%% >= %.1f%%)\n",
                                    nm[bi], pct2, merge_min_pct);
                    } else {
                        merged.boards[bi] = champ.boards[bi];
                        std::printf("    --- %-10s: KEPT champion (best soup %.1f%% < %.1f%%)\n",
                                    nm[bi], std::max(pct, pct2), merge_min_pct);
                    }
                } else {
                    merged.boards[bi] = champ.boards[bi];
                    std::printf("    --- %-10s: KEPT champion (soup %.1f%% < %.1f%%)\n", nm[bi], pct, merge_min_pct);
                }
            }
        } else {
            std::printf("=== PER-BOARD CHERRY-PICK MERGE (threshold >= %.1f%% on 160g unseen D8+EX16) ===\n", merge_min_pct);
            for (int bi = 0; bi < 3; ++bi) {
                double pct = run_gate_h2h(nm[bi], champ.boards[bi].blocked, &cand, &champ,
                                          9770000ULL + seed_off * 10000ULL + bi * 1000ULL);
                if (pct >= merge_min_pct) {
                    merged.boards[bi] = cand.boards[bi];
                    ++promoted_cnt;
                    std::printf("    >>> %-10s: PROMOTED candidate (%.1f%% >= %.1f%%)\n", nm[bi], pct, merge_min_pct);
                } else {
                    merged.boards[bi] = champ.boards[bi];
                    std::printf("    --- %-10s: KEPT champion (cand %.1f%% < %.1f%%)\n", nm[bi], pct, merge_min_pct);
                }
            }
        }
        merged.ready.store(true);
        save_eval_v5_bank(merged, out_model_path);
        std::printf("MERGE COMPLETE: promoted=%d/3 boards -> %s\n", promoted_cnt, out_model_path.c_str());
        return (promoted_cnt > 0) ? 0 : 10;
    }

    // Mode A: Assemble 3 .v5b board files into OTHE v5 model (pure CPU I/O, no GPU init needed!)
    if (!assemble_files.empty()) {
        if (out_model_path.empty()) { std::printf("Missing --out\n"); return 2; }
        PatternEvalBank bank;
        for (int bi = 0; bi < 3; ++bi) {
            if (!load_single_board_v5b(assemble_files[bi], bank.boards[bi])) {
                std::printf("FAIL loading board file %s\n", assemble_files[bi].c_str());
                return 3;
            }
        }
        bank.ready.store(true);
        save_eval_v5_bank(bank, out_model_path);
        std::printf("[GPU-ASSEMBLE] Wrote 3-board OTHE v5 -> %s\n", out_model_path.c_str());
        if (!gate_ref.empty()) {
            PatternEvalBank chk, ref;
            if (chk.load(out_model_path.c_str()) == 3 && ref.load(gate_ref.c_str()) == 3) {
                const char* nm[3] = {"4-Hole", "Octagon-12", "Cross-16"};
                for (int bi = 0; bi < 3; ++bi)
                    run_gate_h2h(nm[bi], chk.boards[bi].blocked, &chk, &ref, 9550000ULL + seed_off * 10000ULL + bi * 1000ULL);
            }
        }
        return 0;
    }

    GpuEnv gpu;
    if (!gpu.init(kernel_path)) {
        std::printf("[GPU] Unavailable -> exiting with code 42 (CPU fallback)\n");
        return 42;
    }

    // Mode MATCH: GPU Massive Parallel Arena (1000s of independent D2/D3 games in seconds!)
    if (!match_a.empty() && !match_b.empty()) {
        PatternEvalBank mA, mB;
        if (mA.load(match_a.c_str()) != 3 || mB.load(match_b.c_str()) != 3) {
            std::printf("FAIL load models %s / %s\n", match_a.c_str(), match_b.c_str()); return 3;
        }
        return run_gpu_match_arena(gpu, mA, mB, match_pairs, sp_depth, 2026888000ULL + seed_off * 10000ULL) ? 0 : 4;
    }

    // Mode SP: GPU Massively Parallel Independent Self-Play (D2_GPU/D3_GPU games -> SHRD v1, zero-idle stop-file!)
    if (!sp_model_path.empty() && sp_board >= 0 && sp_board < 3) {
        PatternEvalBank bank;
        if (bank.load(sp_model_path.c_str()) != 3) { std::printf("FAIL load %s\n", sp_model_path.c_str()); return 3; }
        uint64_t seed = 2026777000ULL + seed_off * 1000000ULL + static_cast<uint64_t>(sp_board) * 99991ULL;
        return run_gpu_selfplay_shard(gpu, bank.boards[sp_board], sp_board, sp_games, sp_depth, seed, sp_out_shard, sp_stop_file) ? 0 : 4;
    }

    // Mode B: Single-board GPU train (used by overlapped CPU<->GPU orchestrator!)
    if (!shard_path.empty()) {
        if (out_board_path.empty()) { std::printf("Missing --out-board\n"); return 2; }
        LoadedShard sh;
        if (!load_shard(shard_path, sh, 1.0f)) return 3;
        for (const auto& rs : replay_specs) {
            std::string rp; float rwt = 0.35f;
            parse_replay_arg(rs, rp, rwt);
            if (!load_shard(rp, sh, rwt)) return 3;
            std::printf("  [GPU] Blended %s (wt=%.2f) -> total samples=%u\n", rp.c_str(), rwt, sh.hdr.n_samples);
        }
        PatternEvalBank init_bank;
        const TrainedBoardEval* init_tb = nullptr;
        if (!init_model_path.empty() && init_bank.load(init_model_path.c_str()) == 3 && sh.hdr.board_idx < 3) {
            init_tb = &init_bank.boards[sh.hdr.board_idx];
        }
        TrainedBoardEval tb;
        double tr = 0, vr = 0;
        train_board_on_gpu(gpu, sh, tb, init_tb, epochs, batch_size, lr0, ridge, lambda_tv, shrink_prior, tr, vr, l2_anchor);
        save_single_board_v5b(out_board_path, tb);
        return 0;
    }

    // Mode C: Full 3-board shard directory
    if (!shards_dir.empty() && !out_model_path.empty()) {
        PatternEvalBank bank, init_bank;
        bool has_init = (!init_model_path.empty() && init_bank.load(init_model_path.c_str()) == 3);
        std::string rdir; float rwt = 0.35f;
        if (!replay_dir_spec.empty()) parse_replay_arg(replay_dir_spec, rdir, rwt);
        for (int bi = 0; bi < 3; ++bi) {
            LoadedShard sh;
            std::string sp = shards_dir + "/board_" + std::to_string(bi) + ".shard";
            if (!load_shard(sp, sh, 1.0f)) return 3;
            if (!rdir.empty()) {
                std::string rp = rdir + "/board_" + std::to_string(bi) + ".shard";
                load_shard(rp, sh, rwt);
            }
            double tr = 0, vr = 0;
            train_board_on_gpu(gpu, sh, bank.boards[bi], has_init ? &init_bank.boards[bi] : nullptr,
                               epochs, batch_size, lr0, ridge, lambda_tv, shrink_prior, tr, vr);
        }
        bank.ready.store(true);
        save_eval_v5_bank(bank, out_model_path);
        std::printf("[GPU] Saved 3-board OTHE v5 -> %s\n", out_model_path.c_str());
        if (!gate_ref.empty()) {
            PatternEvalBank chk, ref;
            if (chk.load(out_model_path.c_str()) == 3 && ref.load(gate_ref.c_str()) == 3) {
                const char* nm[3] = {"4-Hole", "Octagon-12", "Cross-16"};
                for (int bi = 0; bi < 3; ++bi)
                    run_gate_h2h(nm[bi], chk.boards[bi].blocked, &chk, &ref, 9550000ULL + seed_off * 10000ULL + bi * 1000ULL);
            }
        }
        return 0;
    }

    std::printf("Usage:\n"
                "  02_gpu_trainer_v5 --shard <b.shard> --out-board <b.v5b> [--replay <prev:wt>] [--epochs 24] [--batch 8192]\n"
                "  02_gpu_trainer_v5 --assemble <b0.v5b> <b1.v5b> <b2.v5b> --out <out.bin> [--gate <ref.bin>]\n"
                "  02_gpu_trainer_v5 --shards <dir> --out <out.bin> [--replay-dir <prev:wt>] [--gate <ref.bin>]\n");
    return 1;
}
