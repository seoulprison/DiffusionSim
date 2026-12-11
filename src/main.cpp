#include "SimParams.h"
#include "Diffusion1D.h"
#include "Analytic.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <iostream>
#include <fstream>

using namespace std;

namespace
{
	bool RunSimulation(const SimParams& params, const string& outputFile)
	{
		Diffusion1D sim(params.cellCount);

		// Set Boundary Conditions
		sim.SetBoundary(1.0, 0.0);

		// Repeat the simulation for the specified number of steps
		for (size_t step = 0; step < params.stepCount; ++step)
		{
			sim.Step(params.r);
		}

		const double t = params.stepCount * params.Dt();

		// Output the results to a file
		ofstream file(outputFile);
		if (!file)
		{
			cerr << "Error: cannot open" << outputFile << '\n';
			return false;
		}
		
		file << "x,numerical,analytic,error\n";

		double maxError = 0.0;
		double maxErrorX = 0.0;

		const auto& values = sim.GetValues();
		
		for (std::size_t i = 0; i < values.size(); ++i)
		{
			const double x = i * params.dx;
			const double numerical = values[i];
			const double analytic = Analytic::Predeposition(x, t, params.diffusivity, 1.0);
			const double error = abs(numerical - analytic);

			file << x << ',' << numerical << ',' << analytic << ',' << error << '\n';

			if (error > maxError)
			{
				maxError = error;
				maxErrorX = x;
			}
		}

		cout << "Saved " << outputFile << " (r = " << params.r << ", t = " << t << ", max error = " << maxError << " at x = " << maxErrorX << ")\n";
		
		return true;
	}
}

int main()
{
	SimParams stable;
	if(!RunSimulation(stable, "result_stable.csv"))
	{
		return 1;
	}
	
	// Unstable Test
	SimParams unstable;
	unstable.r = 0.6;
	unstable.stepCount = 50;

	if (!RunSimulation(unstable, "result_unstable.csv"))
	{
		return 1;
	}

	return 0;
}