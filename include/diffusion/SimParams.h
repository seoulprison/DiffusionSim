#pragma once
#include <cstddef>

namespace diffusion
{

/// 1D 시뮬레이션의 시간 적분 방식
enum class Scheme
{
    ExplicitFTCS,           ///< 명시적 FTCS. 단계당 비용이 작지만 r ≤ 0.5에서만 안정
    ImplicitBackwardEuler   ///< 암시적 Backward Euler. 단계마다 연립방정식을 풀지만 r과 무관하게 안정
};

/// 1D 시뮬레이션 조건
///
/// 조건을 한곳에 모아 두고, 실험마다 필요한 값만 덮어써서 사용한다.
struct SimParams
{
    std::size_t cellCount = 101;            ///< 격자 칸 수 (Δx = 0.01이면 길이 1)
    double dx = 0.01;                       ///< 칸 간격 Δx
    double diffusivity = 1.0;               ///< 확산계수 D
    double r = 0.4;                         ///< 무차원 수 r = D·Δt / Δx²
    std::size_t stepCount = 2000;           ///< 시간 단계 수
    Scheme scheme = Scheme::ExplicitFTCS;   ///< 시간 적분 방식

    /// 시간 간격 Δt = r·Δx² / D
    ///
    /// Δt를 멤버로 저장하지 않고 r에서 매번 계산한다.
    /// r이나 Δx만 바꿔도 Δt가 자동으로 맞춰져 값이 서로 어긋날 수 없다.
    double Dt() const { return r * dx * dx / diffusivity; }
};

} // namespace diffusion
