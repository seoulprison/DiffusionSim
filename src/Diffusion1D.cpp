#include "diffusion/Diffusion1D.h"
#include "diffusion/Tridiagonal.h"

#include <span>
#include <stdexcept>
#include <utility>

namespace diffusion
{

Diffusion1D::Diffusion1D(std::size_t cellCount)
    : current(cellCount, 0.0)
    , next(cellCount, 0.0)
{
    // 이후의 front()/back() 접근과 내부 칸 루프는 모두 크기 ≥ 3을 전제로 한다.
    if (cellCount < 3)
    {
        throw std::invalid_argument("Diffusion1D: cellCount must be >= 3");
    }

    // 암시적 방법의 미지수는 양 끝을 제외한 내부 칸뿐이다.
    const std::size_t interior = cellCount - 2;
    lowerDiag.resize(interior);
    mainDiag.resize(interior);
    upperDiag.resize(interior);
    rhs.resize(interior);
    scratch.resize(interior);
}

void Diffusion1D::SetBoundary(double left, double right)
{
    leftValue = left;
    rightValue = right;

    // 첫 단계 계산에서 바로 경계값이 쓰이도록 current에도 즉시 반영한다.
    current.front() = leftValue;
    current.back() = rightValue;
}

void Diffusion1D::Step(double r)
{
    // 읽기는 current, 쓰기는 next. 같은 배열을 갱신하면 이웃 값이 이미
    // 다음 시간의 값으로 바뀐 상태에서 읽히게 된다.
    // 루프 조건을 i + 1 < size로 쓰는 것은 size_t 뺄셈의 언더플로를 피하기 위함이다.
    for (std::size_t i = 1; i + 1 < current.size(); ++i)
    {
        next[i] = current[i]
                + r * (current[i - 1] - 2.0 * current[i] + current[i + 1]);
    }

    // swap 이후 next에는 이전 단계의 값이 남아 있으므로 경계를 다시 써 준다.
    next.front() = leftValue;
    next.back() = rightValue;

    // 벡터 내부 포인터만 교환하므로 O(1)
    std::swap(current, next);
}

// Backward Euler:
//   C_i^(n+1) − r·(C_(i-1)^(n+1) − 2·C_i^(n+1) + C_(i+1)^(n+1)) = C_i^n
// 내부 칸마다  −r·C_(i-1) + (1+2r)·C_i − r·C_(i+1) = C_i^n  인 삼중대각 연립방정식이 된다.
void Diffusion1D::StepImplicit(double r)
{
    const std::size_t m = current.size() - 2;

    // 용량이 이미 확보되어 있으므로 assign은 재할당하지 않는다.
    lowerDiag.assign(m, -r);
    mainDiag.assign(m, 1.0 + 2.0 * r);
    upperDiag.assign(m, -r);

    for (std::size_t i = 0; i < m; ++i)
    {
        rhs[i] = current[i + 1];
    }

    // 경계값은 이미 알고 있는 값이므로 좌변에서 우변으로 옮긴다.
    rhs[0] += r * leftValue;
    rhs[m - 1] += r * rightValue;

    // 해를 next의 내부 구간에 직접 기록한다 (별도 복사 없음).
    Tridiagonal::Solve(lowerDiag, mainDiag, upperDiag, rhs,
                       std::span<double>(next).subspan(1, m), scratch);

    next.front() = leftValue;
    next.back() = rightValue;

    std::swap(current, next);
}

const std::vector<double>& Diffusion1D::GetValues() const
{
    return current;
}

} // namespace diffusion
