#pragma once
#include <cstddef>
#include <vector>

class Diffusion2D
{
public:
	explicit Diffusion2D(std::size_t width, std::size_t height);

	void SetTopWindow(std::size_t xBegin, std::size_t xEnd, double value);

	void Step(double r);

	double At(std::size_t x, std::size_t y) const { return current[Index(x, y)]; }

	std::size_t Width() const { return width; }
	std::size_t Height() const { return height; }

private:
	std::size_t Index(std::size_t x, std::size_t y) const { return y * width + x; }

	std::size_t width;
	std::size_t height;
	std::vector<double> current;
	std::vector<double> next;
};