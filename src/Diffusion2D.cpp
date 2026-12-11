#include "Diffusion2D.h"

#include <algorithm>
#include <utility>

Diffusion2D::Diffusion2D(std::size_t gridWidth, std::size_t gridHeight)
	: width(gridWidth), height(gridHeight), current(gridWidth * gridHeight, 0.0), next(gridWidth * gridHeight, 0.0)
{
}

void Diffusion2D::SetTopWindow(std::size_t xBegin, std::size_t xEnd, double value)
{
	const std::size_t end = std::min(xEnd, width);

	for(std::size_t x = xBegin; x < end; ++x)
	{
		current[Index(x, 0)] = value;
		next[Index(x, 0)] = value;
	}
}

void Diffusion2D::Step(double r)
{
	for(std::size_t y = 1; y + 1 < height; ++y)
	{
		for(std::size_t x = 1; x + 1 < width; ++x)
		{
			const double c = current[Index(x, y)];

			const double neighbors = current[Index(x - 1, y)] + current[Index(x + 1, y)] + current[Index(x, y - 1)] + current[Index(x, y + 1)];

			next[Index(x, y)] = c + r * (neighbors - 4.0 * c);
		}
	}
	std::swap(current, next);
}
