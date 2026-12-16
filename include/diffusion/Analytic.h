#pragma once
#include <cmath>

namespace diffusion
{

/// 수치 결과를 검증하기 위한 해석해 모음
///
/// 상태가 없는 순수 계산이므로 클래스 대신 namespace 안의 자유 함수로 둔다.
namespace Analytic
{
    /// 선확산(표면 농도 고정, 반무한 매질)의 해석해
    ///
    /// C(x, t) = Cs · erfc( x / (2·√(D·t)) )
    ///
    /// @param x        표면으로부터의 깊이
    /// @param t        경과 시간 (t > 0)
    /// @param D        확산계수
    /// @param surface  표면 농도 Cs
    ///
    /// 반무한 매질을 가정하므로, 유한한 격자의 반대쪽 경계 근처에서는
    /// 수치해와 차이가 생긴다 (모델 가정의 차이이며 계산 오차가 아님).
    inline double Predeposition(double x, double t, double D, double surface)
    {
        return surface * std::erfc(x / (2.0 * std::sqrt(D * t)));
    }
}

} // namespace diffusion
