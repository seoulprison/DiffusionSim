#include "Diffusion1D.h"

#include <stdexcept>   // std::invalid_argument
#include <utility>     // std::swap

Diffusion1D::Diffusion1D(std::size_t cellCount)
    : current(cellCount, 0.0)
    , next(cellCount, 0.0)
{
    // [6일차] 잘못된 크기는 생성 시점에 막는다 (이후 함수들은 크기 ≥ 3을 전제)
    if (cellCount < 3)
    {
        throw std::invalid_argument("Diffusion1D: cellCount must be >= 3");
    }
}

void Diffusion1D::SetBoundary(double left, double right)
{
    leftValue = left;
    rightValue = right;

    current.front() = leftValue;
    current.back() = rightValue;
}

void Diffusion1D::Step(double r)
{
    for (std::size_t i = 1; i + 1 < current.size(); ++i)
    {
        next[i] = current[i]
                + r * (current[i - 1] - 2.0 * current[i] + current[i + 1]);
    }

    next.front() = leftValue;
    next.back() = rightValue;

    std::swap(current, next);
}

const std::vector<double>& Diffusion1D::GetValues() const
{
    return current;
}
