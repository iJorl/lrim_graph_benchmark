#include "npy.hpp"
#include <gflags/gflags.h>

#ifndef GFLAGS_GFLAGS_H_
namespace gflags = google;
#endif

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <tuple>
#include <stack>


DEFINE_uint64(L, 7, "provide the exponent of the size, where size L = 2^exponent");
DEFINE_uint64(seed, 42, "provide the seed as positive integer");
DEFINE_uint64(samples, 1000, "provide the number of samples to generate");
DEFINE_uint64(every, 20, "provide the number of cluster updates between samples");
DEFINE_uint64(equpdates, 500, "provide the number of updates the program should equilibrate");
DEFINE_double(sigma, 0.6, "provide the value of sigma");
DEFINE_double(T, 0.1, "provide the temperature as double");

template<typename T>
std::vector<T> flatten(const std::vector<std::vector<T>> &orig)
{   
    std::vector<T> ret;
    for(const auto &v: orig)
        ret.insert(ret.end(), v.begin(), v.end());                                                                                         
    return ret;
}   

void init_J_file(const int L, const double sigma, std::vector<std::vector<double>> *J)
{
    std::ostringstream name;
    name << "sig" << sigma << "L" << L << "ewald.dat";
    const std::string filename = name.str();

    std::ifstream input_file(filename);

    if(!input_file.is_open())
    {
        std::cout << "File " << filename << " not found" << std::endl;
        exit(99);
    }

    int i, j;
    double placeholder;
    while(input_file >> i >> j >> placeholder)
    {
        (*J)[i][j] = 0.5 * placeholder;
    }
    input_file.close();

}

void init_J_from_function(const int L, const double sigma, std::vector<std::vector<double>> *J, const bool nearest_neighbor=false)
{
    if (nearest_neighbor)
    {
        (*J)[1][0]  = 1.0;
        (*J)[L-1][0] = 1.0;
        (*J)[0][1]  = 1.0;
        (*J)[0][L-1] = 1.0;
    }
    else
    {
        for (int i=0; i<L; ++i)
        {
            for(int j=0; j<L; ++j)
            {
                int dist_x = i > L/2 ? std::abs(i-L) : i;
                int dist_y = j > L/2 ? std::abs(j-L) : j;
                (*J)[i][j] = std::pow(dist_x*dist_x+dist_y*dist_y, -(1+sigma/2));
            }
        }
    }

    (*J)[0][0] = 0;
}

void randomly_init_spins(std::mt19937_64& random_generator, std::vector<std::vector<int>> *lattice)
{
    int L = (*lattice)[0].size();
    std::uniform_real_distribution<double> zero_to_one(0.0, 1.0);
    for ( int i = 0; i < L; ++i)
    {
        for ( int j = 0; j < L; ++j)
        {
            if (zero_to_one(random_generator) < 0.5)
            {
                (*lattice)[i][j] = -1;
            }
        }
    }
}

void print_lattice(const std::vector<std::vector<int>> &lattice)
{
    for ( int i = 0; i < (int)lattice[0].size(); ++i)
    {
        for ( int j = 0; j < (int)lattice[0].size(); ++j)
        {
            std::cout << ((lattice[i][j] == 1) ? 1 : 0);
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

int measure_magnetization(const std::vector<std::vector<int>> &config)
{
    int magnetization = 0;
    for ( int i = 0; i < (int)config[0].size(); ++i)
    {
        for ( int j = 0; j < (int)config[0].size(); ++j)
        {
            magnetization += config[i][j];
        }
    }
    return magnetization;
}

class walker_alias
{
public:
    double initialize_probabilities(const std::vector<std::vector<double>> &J);
    std::pair<int, int> sample(std::mt19937_64& random_number_generator);
private:
    std::vector<std::tuple<int, int, double>> prob, alias;
    std::uniform_int_distribution<int> random_element;
    std::uniform_real_distribution<double> zero_to_one;
};

std::pair<int, int> walker_alias::sample(std::mt19937_64& random_number_generator)
{
    int sampled_random_element = random_element(random_number_generator);
    double random_coin = zero_to_one(random_number_generator);


    if(random_coin <= std::get<2>(prob[sampled_random_element]))
    {
        return std::pair<int, int>(std::get<0>(prob[sampled_random_element]), std::get<1>(prob[sampled_random_element]));
    }
    else
    {
        return std::pair<int, int>(std::get<0>(alias[sampled_random_element]), std::get<1>(alias[sampled_random_element]));
    }
}

double walker_alias::initialize_probabilities(const std::vector<std::vector<double>> &J)
{
    std::vector<std::tuple<int, int, double>> probabilities;
    int L = (int)J[0].size();
    unsigned int number_of_elements = L * L;

    random_element = std::uniform_int_distribution<int>(0, L * L - 1);
    zero_to_one = std::uniform_real_distribution<double>(0.0, 1.0);

    double lambda = 0.0;
    for(int i = 0; i < L; ++i)
    {
        for(int j = 0; j < L; ++j)
        {
            lambda += J[i][j];
        }
    }

    for(int i = 0; i < L; ++i)
    {
        for(int j = 0; j < L; ++j)
        {
            double lambda_ij = J[i][j] / lambda;
            probabilities.emplace_back(std::tuple<int, int, double>(i, j, lambda_ij * number_of_elements));
        }
    }

    // std::cout << "Size: " << probabilities.size() << std::endl;
    std::vector<bool> completly_drained(probabilities.size(), false);
    unsigned int drained = 0;
    while(drained < probabilities.size() - 1)
    {
        for(unsigned int l = 0; l < probabilities.size(); ++l)
        {
            if(!completly_drained[l] && std::get<2>(probabilities[l]) <= 1.0)
            {
                for(unsigned int g = 0; g < probabilities.size(); ++g)
                {
                    if(l != g)
                    {
                        if(std::get<2>(probabilities[g]) >= 1.0)
                        {
                            prob.emplace_back(probabilities[l]);
                            alias.emplace_back(probabilities[g]);
                            std::get<2>(probabilities[g]) = std::get<2>(probabilities[g]) - (1.0 - std::get<2>(probabilities[l]));
                            completly_drained[l] = true;
                            ++drained;
                            break;
                        }
                    }
                }
            }
        }
    }
    prob.emplace_back(probabilities[L * L - 1]);
    return lambda;
}

void measure_and_write(const std::vector<std::vector<double>> &J, std::vector<std::vector<int>> &lattice, int counter, std::string filename)
{
    const unsigned long L = lattice[0].size();
    std::vector<std::vector<double>> energy_per_spin(L, std::vector<double>(L));

    for(int a=0; a<L*L; ++a)
    {
        for(int b=a; b<L*L; ++b)
        {
            int k = a/L;
            int l = a%L;

            int i = b/L;
            int j = b%L;
            int dist_x = std::abs(k-i);
            int dist_y = std::abs(l-j);

            auto energy = lattice[i][j]*lattice[k][l]*J[dist_x][dist_y];
            energy_per_spin[i][j] += energy;
            energy_per_spin[k][l] += energy;
        }
    }

    // for(int c=0; c<L; ++c)
    // {
    //     for(int d=0; d<L; ++d)
    //     {
    //         std::cout << energy_per_spin[c][d] << std::endl;
    //     }
    // }

    std::string path = filename + std::to_string(counter) + "_config.npy";
    std::string energy_path = filename + std::to_string(counter) + "_energy.npy";

    // Write Lattice
    npy::npy_data<int> config;
    config.data = flatten(lattice);
    config.shape = {L, L};
    npy::write_npy(path, config);

    // Write Energy
    npy::npy_data<double> energies;
    energies.data = flatten(energy_per_spin);
    energies.shape = {L, L};
    npy::write_npy(energy_path, energies);

}

void cluster_monte_carlo(const std::vector<std::vector<double>> &J, double beta, int samples, int every, int equpdates, std::vector<std::vector<int>> *lattice, std::mt19937_64 & random_number_generator, std::string filename)
{
    walker_alias my_alias_walker;
    double lambda = my_alias_walker.initialize_probabilities(J) * beta;
    std::uniform_int_distribution< int> zero_to_lattice_size(0, (*lattice)[0].size() - 1);
    const unsigned long L = (*lattice)[0].size();
    std::poisson_distribution<int> poisson_distribution(2.0 * lambda);

    int total_updates = every*(samples+1)+equpdates;
    int counter = 0;
    for(int i = 0; i < total_updates; ++i)
    {
        std::stack<std::pair<int, int>> stack;
        //chose random spin, put on stack and flip
        int random_position_x = zero_to_lattice_size(random_number_generator);
        int random_position_y = zero_to_lattice_size(random_number_generator);
        stack.emplace(std::pair<int, int>(random_position_x, random_position_y));
        (*lattice)[random_position_x][random_position_y] = -(*lattice)[random_position_x][random_position_y];

        int cluster_size = 0;
        while(stack.size() > 0)
        {
            int n_i = poisson_distribution(random_number_generator);
            std::tuple<int, int> coord = stack.top();
            stack.pop();
            for(int event = 0; event < n_i; ++event)
            {
                const std::pair<int, int> offset = my_alias_walker.sample(random_number_generator);
                const std::pair<int, int> new_coordinates((std::get<0>(offset) + std::get<0>(coord)) % L, (std::get<1>(offset) + std::get<1>(coord)) % L);
                if((*lattice)[random_position_x][random_position_y] != (*lattice)[std::get<0>(new_coordinates)][std::get<1>(new_coordinates)])
                {
                    stack.emplace(new_coordinates);
                    (*lattice)[std::get<0>(new_coordinates)][std::get<1>(new_coordinates)] = -(*lattice)[std::get<0>(new_coordinates)][std::get<1>(new_coordinates)];
                }
            }
            ++cluster_size;
        }
        if(i % every == 0 and i > equpdates)
        {
            measure_and_write(J, (*lattice), counter, filename);
            ++counter;
        }
    }
}




int main(int argc, char *argv[])
{
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    const int L = FLAGS_L;
    const double sigma = FLAGS_sigma;
    const int seed = FLAGS_seed;
    const int samples = FLAGS_samples;
    const int every = FLAGS_every;
    const int equpdates = FLAGS_equpdates;
    
    const double T = FLAGS_T;
    const double beta = 1.0 / T;

    std::ostringstream name;
    name << "S" << seed << "T" << T << "sig" << sigma << "L" << L << "Equilibrium";
    const std::string filename = name.str();

    std::mt19937_64 random_number_generator(seed);
    std::vector<std::vector<int>> lattice(L, std::vector<int>(L, 1));
    std::vector<std::vector<double>> J(L, std::vector<double>(L, 0));

    std::ofstream info_file(filename + "_info.dat");
    info_file << "Info" << '\n' << "L: " << L << "\tsigma: " << sigma << "\tseed: " << seed << "\tT: " << T << "\tbeta: " << beta << '\n';
    info_file.close();

    // init_J_file(L, sigma, &J);
    init_J_from_function(L, sigma, &J);


    randomly_init_spins(random_number_generator, &lattice);
    cluster_monte_carlo(J, beta, samples, every, equpdates, &lattice, random_number_generator, filename);
}
