#pragma once
#include <cmath>

namespace Analytic
{
	inline double Predeposition(double x, double t, double D, double surface)
	{
		return surface * std::erfc(x / (2.0 * std::sqrt(D * t)));
	}
}