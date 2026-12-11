#include "SimParams.h"
#include "Diffusion1D.h"
#include <iostream>
#include <fstream>

using namespace std;

int main()
{
	SimParams params;
	Diffusion1D sim(params.cellCount);

	// Set Boundary Conditions
	sim.SetBoundary(1.0, 0.0);

	// Repeat the simulation for the specified number of steps
	for (size_t step = 0; step < params.stepCount; ++step)
	{
		sim.Step(params.r);
	}

	// Output the results to a file
	ofstream file("result.csv");
	if (!file)
	{
		cerr << "Error opening file for writing." << endl;
		return 1;
	}
	
	file << "x,concentration\n";

	const auto& values = sim.GetValues();
	for (size_t i = 0; i < values.size(); ++i)
	{
		file << i * params.dx << "," << values[i] << "\n";
	}

	// Ouput the complete result to the console
	cout << "Saved result.csv (" << params.stepCount << "steps, t = " << params.stepCount * params.Dt() << "\n";

	return 0;
}