// Native bound inference on the same resident FP32 observations as Python.
// Binary input: uint32 row_count, then row_count * 3901 FP32 values
// (dmrs[2400], srs[1500], doppler[1]); first half SRS, second half missing SRS.
// Only Session::Run is timed. Setup, row copies, output snapshots and disk excluded.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <windows.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>

int wmain(int argc,wchar_t** argv) {
    try {
        if (argc!=7) throw std::runtime_error("runtime.dll model.onnx custom.dll-or-dash inputs.bin outputs.bin timings.json");
        HMODULE library=LoadLibraryW(argv[1]);
        if (!library) throw std::runtime_error("Cannot load runtime DLL");
        auto get_base=reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(GetProcAddress(library,"OrtGetApiBase"));
        if (!get_base) throw std::runtime_error("OrtGetApiBase missing");
        const OrtApi* api=get_base()->GetApi(ORT_API_VERSION);
        if (!api) throw std::runtime_error("ORT API20 required");
        Ort::InitApi(api);
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"student_native");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1); opts.SetInterOpNumThreads(1);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.intra_op.allow_spinning","0");
        opts.AddConfigEntry("session.inter_op.allow_spinning","0");
        if (std::wstring(argv[3])!=L"-") opts.RegisterCustomOpsLibrary(argv[3]);
        Ort::Session session(env,argv[2],opts);
        std::ifstream input(argv[4],std::ios::binary);
        uint32_t count=0; input.read(reinterpret_cast<char*>(&count),sizeof(count));
        if (!input || count<2 || count>64 || count%2) throw std::runtime_error("Invalid row count");
        constexpr size_t row_size=3901,output_size=8400;
        std::vector<float> rows(count*row_size);
        input.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(float));
        if (!input || input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Invalid input size");
        std::vector<float> dmrs(2400),srs(1500),doppler(1),output(output_size),snapshots(count*output_size);
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        const std::array<int64_t,5> ds{1,1,4,2,300},ys{1,1,2,300,14};
        const std::array<int64_t,4> ss{1,1,5,300};
        const std::array<int64_t,2> fs{1,1};
        auto d=Ort::Value::CreateTensor<float>(memory,dmrs.data(),dmrs.size(),ds.data(),ds.size());
        auto s=Ort::Value::CreateTensor<float>(memory,srs.data(),srs.size(),ss.data(),ss.size());
        auto f=Ort::Value::CreateTensor<float>(memory,doppler.data(),doppler.size(),fs.data(),fs.size());
        auto y=Ort::Value::CreateTensor<float>(memory,output.data(),output.size(),ys.data(),ys.size());
        Ort::IoBinding binding(session);
        binding.BindInput("dmrs",d); binding.BindInput("srs",s); binding.BindInput("doppler",f);
        Ort::AllocatorWithDefaultOptions allocator;
        auto output_name=session.GetOutputNameAllocated(0,allocator);
        binding.BindOutput(output_name.get(),y);
        Ort::RunOptions run_options;
        std::vector<double> times;
        for (uint32_t row=0;row<count;++row) {
            const float* src=rows.data()+row*row_size;
            std::copy(src,src+2400,dmrs.begin());
            std::copy(src+2400,src+3900,srs.begin()); doppler[0]=src[3900];
            if (row==0 || row==count/2)
                for (int warm=0;warm<3;++warm) session.Run(run_options,binding);
            auto start=std::chrono::steady_clock::now();
            session.Run(run_options,binding);
            auto end=std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double,std::micro>(end-start).count());
            std::copy(output.begin(),output.end(),snapshots.begin()+row*output_size);
        }
        std::ofstream result(argv[5],std::ios::binary);
        result.write(reinterpret_cast<const char*>(snapshots.data()),snapshots.size()*sizeof(float));
        std::ofstream timing(argv[6]); timing<<"[";
        for (size_t i=0;i<times.size();++i) { if(i) timing<<","; timing<<times[i]; }
        timing<<"]\n";
        if (!result || !timing) throw std::runtime_error("Cannot save outputs");
        // Keep the loaded ORT module alive until all ORT RAII objects are destroyed.
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
