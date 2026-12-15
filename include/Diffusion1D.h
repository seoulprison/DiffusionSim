#pragma once
#include <cstddef>
#include <vector>

// 1D 격자 상태 + FTCS 한 단계
class Diffusion1D
{
public:
    // [6일차] 칸 수가 3 미만이면 std::invalid_argument 예외
    //        (경계 2칸 + 내부 최소 1칸이 있어야 front()/back()/Step이 안전함)
    explicit Diffusion1D(std::size_t cellCount);

    // 양 끝 고정값 설정 (선확산: 왼쪽 1, 오른쪽 0)
    void SetBoundary(double left, double right);

    // 한 시간 단계 진행 (안정 조건: r ≤ 0.5)
    void Step(double r);

    // 현재 농도 분포 조회 (복사 없이, 읽기 전용)
    const std::vector<double>& GetValues() const;

private:
    std::vector<double> current;
    std::vector<double> next;
    double leftValue = 0.0;
    double rightValue = 0.0;
};
