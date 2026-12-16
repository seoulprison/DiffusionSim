#include "diffusion/Diffusion2D.h"
#include "diffusion/ThreadPool.h"

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace diffusion
{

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

    windowBegin = std::min(xBegin, end);
    windowEnd = end;

    // Step 계열 함수는 경계 칸을 쓰지 않으므로, 두 배열에 한 번만 써 두면
    // 교체(swap)를 반복해도 경계값이 유지된다.
    for (std::size_t x = windowBegin; x < windowEnd; ++x)
    {
        current[Index(x, 0)] = value;
        next[Index(x, 0)] = value;
    }
}

bool Diffusion2D::IsMaskCell(std::size_t x) const
{
    return x >= 1 && x + 1 < width && (x < windowBegin || x >= windowEnd);
}

void Diffusion2D::SetMaskBoundary(MaskBoundary mode)
{
    maskBoundary = mode;

    // Reflecting 상태에서 마스크 칸에 쌓인 값을 지워 흡수 경계(0 고정)로 되돌린다.
    if (mode == MaskBoundary::Absorbing)
    {
        for (std::size_t x = 0; x < width; ++x)
        {
            if (IsMaskCell(x))
            {
                current[Index(x, 0)] = 0.0;
                next[Index(x, 0)] = 0.0;
            }
        }
    }
}

// 플럭스 0 경계: 경계 칸을 바로 아래 칸과 같게 두면 경계를 사이에 둔
// 농도 기울기가 0이 되고, Fick 제1법칙(J = −D·∂C/∂x)에 따라 플럭스도 0이 된다.
void Diffusion2D::ApplyMaskBoundary()
{
    if (maskBoundary != MaskBoundary::Reflecting)
    {
        return;
    }

    for (std::size_t x = 1; x + 1 < width; ++x)
    {
        if (IsMaskCell(x))
        {
            next[Index(x, 0)] = next[Index(x, 1)];
        }
    }
}

void Diffusion2D::StepRows(double r, std::size_t yBegin, std::size_t yEnd)
{
    // 바깥 y, 안쪽 x: 저장 순서(행 우선)와 같은 순서로 메모리를 연속 접근한다.
    for (std::size_t y = yBegin; y < yEnd; ++y)
    {
        for (std::size_t x = 1; x + 1 < width; ++x)
        {
            const double c = current[Index(x, y)];

            // 좌우 이웃은 메모리상 ±1칸, 상하 이웃은 ±width칸 떨어져 있다.
            const double neighbors = current[Index(x - 1, y)] + current[Index(x + 1, y)]
                                   + current[Index(x, y - 1)] + current[Index(x, y + 1)];

            next[Index(x, y)] = c + r * (neighbors - 4.0 * c);
        }
    }
}

void Diffusion2D::Step(double r)
{
    StepRows(r, 1, height - 1);
    ApplyMaskBoundary();
    std::swap(current, next);
}

void Diffusion2D::StepColumnMajor(double r)
{
    // 계산식은 StepRows와 같고 루프 순서만 반대다.
    // 안쪽 루프의 접근 간격이 width칸이 되어, 격자가 캐시보다 크면 캐시 미스가 급증한다.
    for (std::size_t x = 1; x + 1 < width; ++x)
    {
        for (std::size_t y = 1; y + 1 < height; ++y)
        {
            const double c = current[Index(x, y)];
            const double neighbors = current[Index(x - 1, y)] + current[Index(x + 1, y)]
                                   + current[Index(x, y - 1)] + current[Index(x, y + 1)];
            next[Index(x, y)] = c + r * (neighbors - 4.0 * c);
        }
    }
    ApplyMaskBoundary();
    std::swap(current, next);
}

void Diffusion2D::StepParallel(double r, unsigned threadCount)
{
    const std::size_t rowBegin = 1;
    const std::size_t rowEnd = height - 1;
    const std::size_t rowCount = rowEnd - rowBegin;

    // 내부 행보다 많은 스레드는 할 일이 없으므로 행 수로 제한한다.
    const std::size_t threads = std::clamp<std::size_t>(threadCount, 1, rowCount);

    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);

        for (std::size_t t = 0; t < threads; ++t)
        {
            // 나머지 행이 앞쪽 구간부터 한 행씩 더 배분되도록 균등 분할한다.
            const std::size_t begin = rowBegin + rowCount * t / threads;
            const std::size_t end   = rowBegin + rowCount * (t + 1) / threads;

            // 모든 스레드는 current를 읽기만 하고 next의 서로 다른 행에만 쓴다.
            // 같은 메모리에 동시에 쓰는 일이 없으므로 lock이 필요 없다.
            workers.emplace_back([this, r, begin, end] { StepRows(r, begin, end); });
        }
    }   // workers 소멸 시 jthread가 join → 모든 행 계산 완료

    // 마스크 경계는 y = 1 행의 결과를 읽으므로 모든 스레드가 끝난 뒤에 적용한다.
    ApplyMaskBoundary();
    std::swap(current, next);
}

void Diffusion2D::StepParallel(double r, ThreadPool& pool)
{
    const std::size_t rowBegin = 1;
    const std::size_t rowEnd = height - 1;
    const std::size_t rowCount = rowEnd - rowBegin;
    const std::size_t chunks = std::clamp<std::size_t>(pool.Size(), 1, rowCount);

    // 행 분할 방식은 위 버전과 같고, 스레드를 새로 만들지 않는다는 점만 다르다.
    pool.ParallelFor(chunks, [this, r, rowBegin, rowCount, chunks](std::size_t t)
    {
        const std::size_t begin = rowBegin + rowCount * t / chunks;
        const std::size_t end   = rowBegin + rowCount * (t + 1) / chunks;
        StepRows(r, begin, end);
    });   // ParallelFor는 모든 작업이 끝난 뒤 반환한다.

    ApplyMaskBoundary();
    std::swap(current, next);
}

} // namespace diffusion
