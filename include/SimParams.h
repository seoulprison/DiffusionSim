#pragma once
#include <cstddef>

using namespace std;

struct SimParams
{
	size_t cellCount = 101;
	double dx = 0.01;
	double diffusivity = 0.1;
	double r = 0.4;
	size_t stepCount = 2000;

	double Dt() const { return r * dx * dx / diffusivity; }
};