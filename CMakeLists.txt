# 이 프로젝트를 빌드하는 데 필요한 CMake 최소 버전
cmake_minimum_required(VERSION 3.20)

# 프로젝트 이름과 사용 언어(CXX = C++)
project(DiffusionSim LANGUAGES CXX)

# C++20 사용, 지원하지 않는 컴파일러면 오류로 멈춤
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# src/main.cpp로 DiffusionSim 실행 파일을 만든다
add_executable(DiffusionSim src/main.cpp "include/SimParams.h")

# include 폴더의 헤더를 찾을 수 있게 등록
target_include_directories(DiffusionSim PRIVATE include)