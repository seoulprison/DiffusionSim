# 이 프로젝트를 빌드하는 데 필요한 CMake 최소 버전
cmake_minimum_required(VERSION 3.20)

# 프로젝트 이름과 사용 언어(CXX = C++)
project(DiffusionSim LANGUAGES CXX)

# C++20 사용, 지원하지 않는 컴파일러면 오류로 멈춤
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# main.cpp와 Diffusion1D.cpp로 DiffusionSim 실행 파일을 만든다
# (헤더는 #include로 들어오므로 여기에 적지 않아도 됨)
add_executable(DiffusionSim
    src/main.cpp
    src/Diffusion1D.cpp
 )

# include 폴더의 헤더를 찾을 수 있게 등록
target_include_directories(DiffusionSim PRIVATE include)

# 경고를 엄격하게 켜서 실수를 컴파일 단계에서 잡는다
if(MSVC)
    # /W4: 높은 경고 수준, /utf-8: 한글 주석·문자열 깨짐 방지
    target_compile_options(DiffusionSim PRIVATE /W4 /utf-8)
else()
    # GCC/Clang용 (나중에 GitHub Actions에서 리눅스 빌드할 때 쓰임)
    target_compile_options(DiffusionSim PRIVATE -Wall -Wextra)
endif()

# ===== SFML (CMake가 GitHub에서 받아서 같이 빌드) =====
include(FetchContent)

set(BUILD_SHARED_LIBS OFF)

FetchContent_Declare(
    SFML
    GIT_REPOSITORY https://github.com/SFML/SFML.git
    GIT_TAG        2.6.2 
    GIT_SHALLOW    ON 
)
FetchContent_MakeAvailable(SFML)

# ===== 시각화 실행 파일 =====
add_executable(DiffusionViz
    src/viz_main.cpp
    src/Diffusion2D.cpp
)
target_include_directories(DiffusionViz PRIVATE include)
target_link_libraries(DiffusionViz PRIVATE sfml-graphics)