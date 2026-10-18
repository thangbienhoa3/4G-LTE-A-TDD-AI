#include "onnx_engine.h"
extern "C" void ai_engine_disable(ai_onnx_engine *engine)
{
    if (engine) {
        engine->context = nullptr;
        engine->run = nullptr;
    }
}
