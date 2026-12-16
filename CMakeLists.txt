# 이 프로젝트를 빌드하는 데 필요한 CMake 최소 버전
cmake_minimum_required(VERSION 3.21)   # PROJECT_IS_TOP_LEVEL은 3.21부터 지원

# 프로젝트 이름과 사용 언어(CXX = C++)
project(DiffusionSim LANGUAGES CXX)

# C++20 사용, 지원하지 않는 컴파일러면 오류로 멈춤
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 빌드 옵션
#   이 저장소를 직접 빌드할 때(최상위 프로젝트)는 기본 ON,
#   다른 프로젝트가 FetchContent / add_subdirectory로 가져갈 때는 기본 OFF → 계산 코어만 빌드된다.
#   CI(리눅스 서버)처럼 화면이 없는 환경에서는 시각화를 끈다
#   예) cmake -S . -B build -DDIFFUSION_BUILD_VIZ=OFF
option(DIFFUSION_BUILD_APPS  "Build Sim/Bench executables" ${PROJECT_IS_TOP_LEVEL})
option(DIFFUSION_BUILD_VIZ   "Build SFML heatmap viewer"   ${PROJECT_IS_TOP_LEVEL})
option(DIFFUSION_BUILD_TESTS "Build unit tests"            ${PROJECT_IS_TOP_LEVEL})

# 경고 옵션을 한 곳에서 관리 (타깃마다 복붙하지 않기 위함)
function(diffusion_set_warnings target)
    if(MSVC)
        # /W4: 높은 경고 수준, /utf-8: 한글 주석·문자열 깨짐 방지
        target_compile_options(${target} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endfunction()

# ===== [4일차] 계산 코어 라이브러리 =====
# 여러 실행 파일(Sim, Viz, Bench, Tests)이 같은 계산 코드를 공유한다
# SFML을 전혀 모른다 → 테스트·CI에서 그래픽 없이 빌드 가능
add_library(DiffusionCore STATIC
    src/Diffusion1D.cpp
    src/Diffusion2D.cpp
    src/Tridiagonal.cpp   # [7일차] 암시적 방법용 삼중대각 풀이
    src/ThreadPool.cpp    # [8일차] 스레드 풀
)
# 가져다 쓰는 쪽에서 쓸 별칭. '::'가 들어간 이름은 오타가 나면 설정 단계에서 바로 오류가 난다
add_library(Diffusion::Core ALIAS DiffusionCore)

# PUBLIC: 이 라이브러리를 링크하는 타깃도 include 폴더를 자동으로 쓰게 됨
#   헤더는 include/diffusion/ 아래에 있으므로 #include "diffusion/Diffusion1D.h" 형태로 포함한다
target_include_directories(DiffusionCore PUBLIC include)
diffusion_set_warnings(DiffusionCore)

# [5·8일차] std::jthread 사용 → 리눅스에서는 pthread 링크가 필요
find_package(Threads REQUIRED)
target_link_libraries(DiffusionCore PUBLIC Threads::Threads)

if(DIFFUSION_BUILD_APPS)
    # ===== 1D 계산 + 해석해 비교 + CSV =====
    add_executable(DiffusionSim
        src/main.cpp
    )
    target_link_libraries(DiffusionSim PRIVATE DiffusionCore)
    diffusion_set_warnings(DiffusionSim)

    # ===== [4·5일차] 성능 측정 (반드시 Release로 실행) =====
    add_executable(DiffusionBench
        src/bench_main.cpp
    )
    target_link_libraries(DiffusionBench PRIVATE DiffusionCore)
    diffusion_set_warnings(DiffusionBench)
endif()

# ===== SFML 히트맵 =====
if(DIFFUSION_BUILD_VIZ)
    include(FetchContent)

    set(BUILD_SHARED_LIBS OFF)   # 정적 링크 → DLL 복사 불필요

    FetchContent_Declare(
        SFML
        GIT_REPOSITORY https://github.com/SFML/SFML.git
        GIT_TAG        2.6.2
        GIT_SHALLOW    ON
    )
    FetchContent_MakeAvailable(SFML)

    add_executable(DiffusionViz
        src/viz_main.cpp
    )
    target_link_libraries(DiffusionViz PRIVATE DiffusionCore sfml-graphics)
    diffusion_set_warnings(DiffusionViz)
endif()

# ===== [6일차] 단위 테스트 (GoogleTest) =====
if(DIFFUSION_BUILD_TESTS)
    include(FetchContent)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.15.2
        GIT_SHALLOW    ON
    )
    # MSVC: 우리 프로젝트와 같은 런타임(/MD)을 쓰도록 맞춤 (안 하면 링크 에러)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    add_executable(DiffusionTests
        tests/test_main.cpp
    )
    target_link_libraries(DiffusionTests PRIVATE DiffusionCore GTest::gtest_main)
    diffusion_set_warnings(DiffusionTests)

    include(GoogleTest)
    gtest_discover_tests(DiffusionTests)
endif()
