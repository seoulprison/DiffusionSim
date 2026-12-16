#pragma once
#include <span>

namespace diffusion
{

/// 삼중대각 연립방정식 풀이
namespace Tridiagonal
{
    /// Thomas 알고리즘으로 삼중대각 연립방정식을 O(n)에 푼다.
    ///
    ///   lower[i]·x[i-1] + diag[i]·x[i] + upper[i]·x[i+1] = rhs[i]
    ///
    /// @param lower     아래 대각 (lower[0]은 사용하지 않음)
    /// @param diag      주 대각
    /// @param upper     위 대각 (upper[n-1]은 사용하지 않음)
    /// @param rhs       우변
    /// @param solution  해를 기록할 버퍼
    /// @param scratch   작업 버퍼 (호출마다 메모리를 할당하지 않기 위해 외부에서 받음)
    ///
    /// 모든 span의 길이는 n으로 같아야 한다.
    /// 피벗팅을 하지 않으므로 대각 지배 행렬(|diag| > |lower| + |upper|)을 전제로 한다.
    /// 암시적 확산의 계수(1+2r, −r, −r)는 항상 이 조건을 만족한다.
    ///
    /// @throws std::invalid_argument  길이가 0이거나 서로 다를 때
    void Solve(std::span<const double> lower,
               std::span<const double> diag,
               std::span<const double> upper,
               std::span<const double> rhs,
               std::span<double> solution,
               std::span<double> scratch);
}

} // namespace diffusion
