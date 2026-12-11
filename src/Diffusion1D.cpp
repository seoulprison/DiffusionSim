#include "Diffusion1D.h"
#include <utility>
#include "Diffusion2D.h"

using namespace std;

Diffusion1D::Diffusion1D(size_t cellCount)
	: current(cellCount, 0.0), next(cellCount, 0.0) 
{
}

// Set the boundary values for the diffusion simulation
void Diffusion1D::SetBoundary(double left, double right)
{
	leftValue = left;
	rightValue = right;

	current.front() = leftValue;
	current.back() = rightValue;
}

void Diffusion1D::Step(double r)
{
	// Calculating indoor values based on the diffusion equation

	for (size_t i = 1; i + 1 < current.size(); ++i)
	{
		next[i] = current[i] + r * (current[i - 1] - 2 * current[i] + current[i + 1]);
	}

	// Apply boundary conditions
	next.front() = leftValue;
	next.back() = rightValue;

	// Swap current and next for the next iteration
	swap(current, next);
}

const vector<double>& Diffusion1D::GetValues() const
{
	return current;
}

