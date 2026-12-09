#pragma once
#include <cstddef>
#include <vector>

using namespace std;

class Diffusion1D
{
public:
	explicit Diffusion1D(size_t cellCount);

	void SetBoundary(double left, double right);

	void Step(double r);
	
	const vector<double>& GetValues() const;

private:
	vector<double> current;
	vector<double> next;
	double leftValue = 0.0;
	double rightValue = 0.0;
};