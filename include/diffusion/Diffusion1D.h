#pragma once
#include <cstddef>
#include <vector>

namespace diffusion
{

/// 1차원 확산 방정식 솔버
///
/// 양 끝 농도를 고정한 막대(디리클레 경계)에서 ∂C/∂t = D·∂²C/∂x² 를 시간 방향으로 진행한다.
/// 현재 상태(current)와 다음 상태(next)를 별도 배열로 두고, 한 단계가 끝나면 교체한다.
class Diffusion1D
{
public:
    /// 모든 칸을 0으로 초기화한다.
    /// @throws std::invalid_argument  cellCount < 3 (경계 2칸 + 내부 최소 1칸 필요)
    explicit Diffusion1D(std::size_t cellCount);

    /// 양 끝 경계의 농도를 고정한다. 이후 모든 단계에서 유지된다.
    void SetBoundary(double left, double right);

    /// 명시적 FTCS로 한 단계 진행한다. O(n)
    ///
    /// C_i ← C_i + r·(C_(i-1) − 2·C_i + C_(i+1))
    /// r > 0.5이면 진동하며 발산한다.
    void Step(double r);

    /// 암시적 Backward Euler로 한 단계 진행한다. O(n)
    ///
    /// 공간 미분을 다음 시간의 값으로 계산하므로 r과 무관하게 안정하다.
    /// 대신 시간 방향 정확도가 1차이므로, 큰 r을 쓰면 오차가 Δt에 비례해 커진다.
    void StepImplicit(double r);

    /// 현재 농도 분포 (복사 없이 읽기 전용 참조로 반환)
    const std::vector<double>& GetValues() const;

private:
    std::vector<double> current;
    std::vector<double> next;
    double leftValue = 0.0;
    double rightValue = 0.0;

    // StepImplicit용 작업 버퍼 (내부 칸 수 크기).
    // 매 단계 할당하지 않도록 생성자에서 한 번만 크기를 잡아 둔다.
    std::vector<double> lowerDiag;
    std::vector<double> mainDiag;
    std::vector<double> upperDiag;
    std::vector<double> rhs;
    std::vector<double> scratch;
};

} // namespace diffusion
