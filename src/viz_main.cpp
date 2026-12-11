#include "Diffusion2D.h"

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace
{
	constexpr std::size_t GridWidth = 200;
	constexpr std::size_t GridHeight = 200;
	constexpr unsigned CellPixels = 3;

	constexpr double R = 0.2;
	constexpr int StepPerFrame = 60;

	constexpr std::size_t MaskBegin = 80;
	constexpr std::size_t MaskEnd = 120;

	void FillPixels(const Diffusion2D& sim, std::vector<sf::Uint8>& pixels)
	{
		for (std::size_t y = 0; y < sim.Height(); ++y)
		{
			for (std::size_t x = 0; x < sim.Width(); ++x)
			{
				const double c = std::clamp(sim.At(x, y), 0.0, 1.0);
				const auto gray = static_cast<sf::Uint8>(c * 255.0);

				const std::size_t i = (y * sim.Width() + x) * 4;
				pixels[i + 0] = gray;
				pixels[i + 1] = gray;
				pixels[i + 2] = gray;
				pixels[i + 3] = 255;
			}
		}
	}
}

int main()
{
	// Create the diffusion simulation
	Diffusion2D sim(GridWidth, GridHeight);
	sim.SetTopWindow(MaskBegin, MaskEnd, 1.0);

	// Create the SFML window
	const auto winW = static_cast<unsigned>(GridWidth) * CellPixels;
	const auto winH = static_cast<unsigned>(GridHeight) * CellPixels;
	sf::RenderWindow window(sf::VideoMode(winW, winH), "DiffusionViz - mask window diffusion");
	window.setFramerateLimit(60);

	// Pixel Buffer -> Texture -> Sprite
	std::vector<sf::Uint8> pixels(GridWidth * GridHeight * 4);

	sf::Texture texture;
	if (!texture.create(static_cast<unsigned>(GridWidth), static_cast<unsigned>(GridHeight)))
	{
		return 1;
	}

	sf::Sprite sprite(texture);
	sprite.setScale(static_cast<float>(CellPixels), static_cast<float>(CellPixels));

	// Main Loop
	while (window.isOpen())
	{
		// Events
		sf::Event event;
		while (window.pollEvent(event))
		{
			if (event.type == sf::Event::Closed)
			{
				window.close();
			}
		}

		// Calculate
		for (int i = 0; i < StepPerFrame; ++i)
		{
			sim.Step(R);
		}

		FillPixels(sim, pixels);
		texture.update(pixels.data());

		window.clear();
		window.draw(sprite);
		window.display();
	}

	return 0;
}