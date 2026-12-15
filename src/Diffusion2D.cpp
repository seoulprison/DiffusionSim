#include "Diffusion2D.h"

#include <algorithm>   // std::min
#include <stdexcept>   // std::invalid_argument
#include <thread>      // std::jthread
#include <utility>     // std::swap
#include <vector>

Diffusion2D::Diffusion2D(std::size_t gridWidth, std::size_t gridHeight)
    : width(gridWidth)
    , height(gridHeight)
    , current(gridWidth * gridHeight, 0.0)
    , next(gridWidth * gridHeight, 0.0)
{
    if (gridWidth < 3 || gridHeight < 3)
    {
        throw std::invalid_argument("Diffusion2D: width and height must be >= 3");
    }
}

void Diffusion2D::SetTopWindow(std::size_t xBegin, std::size_t xEnd, double value)
{
    const std::size_t end = std::min(xEnd, width);

    for (std::size_t x = xBegin; x < end; ++x)
    {
        // 두 배열 모두에 써 둔다 → Step이 경계를 안 건드리니 swap 후에도 유지
        current[Index(x, 0)] = value;
        next[Index(x, 0)] = value;
    }
}

// ===== 공통 계산: 행 [yBegin, yEnd)의 내부 칸만 =====
void Diffusion2D::StepRows(double r, std::size_t yBegin, std::size_t yEnd)
{
    for (std::size_t y = yBegin; y < yEnd; ++y)
    {
        for (std::size_t x = 1; x + 1 < width; ++x)
        {
            const double c = current[Index(x, y)];
            const double neighbors = current[Index(x - 1, y)] + current[Index(x + 1, y)]
                                   + current[Index(x, y - 1)] + current[Index(x, y + 1)];
            next[Index(x, y)] = c + r * (neighbors - 4.0 * c);
        }
    }
}

// ===== 기본: 단일 스레드, row-major 순회 =====
void Diffusion2D::Step(double r)
{
    StepRows(r, 1, height - 1);   // 내부 행 전체 (height ≥ 3은 생성자에서 보장)
    std::swap(current, next);
}

// ===== [4일차] 캐시 실험용: column-major 순회 =====
void Diffusion2D::StepColumnMajor(double r)
{
    for (std::size_t x = 1; x + 1 < width; ++x)        // 바깥: x
    {
        for (std::size_t y = 1; y + 1 < height; ++y)   // 안쪽: y → 접근 간격 = width칸
        {
            const double c = current[Index(x, y)];
            const double neighbors = current[Index(x - 1, y)] + current[Index(x + 1, y)]
                                   + current[Index(x, y - 1)] + current[Index(x, y + 1)];
            next[Index(x, y)] = c + r * (neighbors - 4.0 * c);
        }
    }
    std::swap(current, next);
}

// ===== [5일차] 멀티스레드: 내부 행을 구간으로 나눠 분배 =====
void Diffusion2D::StepParallel(double r, unsigned threadCount)
{
    const std::size_t rowBegin = 1;
    const std::size_t rowEnd = height - 1;
    const std::size_t rowCount = rowEnd - rowBegin;

    // 스레드 수는 1 이상, 내부 행 수 이하로 제한 (행보다 스레드가 많으면 낭비)
    const std::size_t threads = std::clamp<std::size_t>(threadCount, 1, rowCount);

    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);

        for (std::size_t t = 0; t < threads; ++t)
        {
            // 행을 최대한 균등하게 나눈다 (나머지는 앞쪽 스레드부터 1행씩 더)
            const std::size_t begin = rowBegin + rowCount * t / threads;
            const std::size_t end   = rowBegin + rowCount * (t + 1) / threads;

            // 각 스레드는 current를 읽기만 하고, next의 서로 다른 행에만 쓴다
            // → 같은 메모리에 동시에 쓰는 일이 없으므로 lock이 필요 없다
            workers.emplace_back([this, r, begin, end] { StepRows(r, begin, end); });
        }
    }   // ← 여기서 workers가 소멸하며 jthread가 자동으로 join (모든 스레드 완료 대기)

    // 모든 스레드가 끝난 뒤에만 swap (끝나기 전에 바꾸면 계산 중인 데이터가 섞임)
    std::swap(current, next);
}
