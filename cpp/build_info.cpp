// Build introspection: what compiled this, and how much parallelism is here.

#include <thread>

#include "quantcore.h"

#if defined(_MSC_VER) || defined(_LIBCPP_VERSION) || defined(_GLIBCXX_HAS_GTHREADS)
#  define QC_HAS_THREADS 1
#else
#  define QC_HAS_THREADS 0
#endif

#define QC_STR2(x) #x
#define QC_STR(x) QC_STR2(x)

extern "C" {

QC_API const char* qc_version(void) {
#if defined(_MSC_VER)
    return "quantcore 1.0.0 (MSVC " QC_STR(_MSC_VER) ", C++17)";
#elif defined(__clang__)
    return "quantcore 1.0.0 (clang " __clang_version__ ", C++17)";
#elif defined(__GNUC__)
    return "quantcore 1.0.0 (gcc " __VERSION__ ", C++17)";
#else
    return "quantcore 1.0.0 (unknown compiler, C++17)";
#endif
}

QC_API int qc_thread_count(void) {
#if QC_HAS_THREADS
    return static_cast<int>(std::thread::hardware_concurrency());
#else
    return 1;
#endif
}

}  // extern "C"
