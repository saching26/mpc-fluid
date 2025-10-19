#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <iostream>
#include <cstdio>
#include <curand_kernel.h>
#include <thread>
#include <chrono>

const int N = 2000;
const float Lx = 100.0f;
const float Ly = 100.0f;
const float v_max = 500.0f;
// const int gridx = 100;
// const int gridy = 100;
const int cell_size = 10;
const float dt= 0.001f;
const int num_cells = cell_size * cell_size;
const int Max_particles_per_cell = 25;
const int threads_per_block = 256;
const int blocks_for_particles = (N + threads_per_block - 1) / threads_per_block;
const int blocks_for_cells = (num_cells + threads_per_block - 1) / threads_per_block;


struct Particle{
    float x,y;
    float vx,vy;
};


__global__ void stream_particles(Particle* particles, int N, float dt, float Lx, float Ly){

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    particles[i].x += particles[i].vx * dt;
    particles[i].y += particles[i].vy * dt;

    if (particles[i].x < 0) particles[i].x += Lx;
    if (particles[i].x > Lx) particles[i].x -= Lx;
    if (particles[i].y < 0) particles[i].y += Ly;
    if (particles[i].y > Ly) particles[i].y -= Ly;

}


__global__ void assign_particles(Particle* particles, int cell_size, int* cell_counts, int* cell_particle_indices, int N, int Max_particles_per_cell){

    int i = blockIdx.x * blockDim.x  + threadIdx.x;  //thread for a particle//

    if (i >= N) return;   //bound check//

    //getting cell index//
    int cellx = static_cast<int>(particles[i].x / cell_size);
    int celly = static_cast<int>(particles[i].y / cell_size);
    int cell_id = celly * cell_size + cellx;

    //particle id in a cell//
    int offset = atomicAdd(&cell_counts[cell_id], 1);

    if (offset >= Max_particles_per_cell) return;

    cell_particle_indices[cell_id * Max_particles_per_cell + offset] = i;
    
}


__global__ void collide_particles(Particle* particles, int* cell_counts, int* cell_particle_indices, int num_cells, int Max_particles_per_cell){

    int cell_id = blockIdx.x * blockDim.x + threadIdx.x; //assigning wach thread to each cell//

    if (cell_id >= num_cells) return; //bound check

    int count = cell_counts[cell_id]; //cell count

    if (cell_counts[cell_id] <= 0) return; //bound check


    float vcmx = 0.0f, vcmy = 0.0f; //declaring centre of mass velocity//

    //To calculate average velocities//
    for (int i = 0; i<count; i++){
        int particle_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        vcmx += particles[particle_id].vx;
        vcmy += particles[particle_id].vy;
        
    }
    vcmx /= count;
    vcmy /= count;


    //Generate random orientation per cell (+90 or -90)//
    int seed = cell_id; // could include time or frame count later
    curandState state;
    curand_init(seed, 0, 0, &state);
    int sign = (curand(&state) & 1) ? 1 : -1;


    //Velocity Rotation//
    for (int i = 0; i<count; i++){
        int particle_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        float v_relx = particles[particle_id].vx - vcmx;
        float v_rely = particles[particle_id].vy - vcmy;

        float v_rotx, v_roty;

        if (sign>0){
            v_rotx = -v_rely;
            v_roty = v_relx;
        } else {
            v_rotx = v_rely;
            v_roty = -v_relx;
        }

        particles[particle_id].vx = vcmx + v_rotx;
        particles[particle_id].vy = vcmy + v_roty;
    }

}


float toGL(float coord, float domain_size){
        return 2.0f * (coord / domain_size) - 1.0f;
    }


__gloabal__ void normalise(Particle* particles, float Lx, float Ly){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    glColor3f(1.0f, 0.5f, 0.2f);
    glVertex2f(toGL(particles[i].x, Lx), toGL(particles[i].y, Ly));
        
}    






int main(){

    //Creating a pointer to Particle and N sized array//
    Particle* h_particles = new Particle[N];

    //Initialising random postitions and velocities//
    for (int i = 0; i<N; i++){
        h_particles[i].x = static_cast<float>(rand()) / RAND_MAX * Lx;
        h_particles[i].y = static_cast<float>(rand()) / RAND_MAX * Ly;
        h_particles[i].vx = 2 * (((static_cast<float>(rand()) / RAND_MAX) - 0.5) * v_max);
        h_particles[i].vy = 2 * (((static_cast<float>(rand()) / RAND_MAX) - 0.5) * v_max);
    } 

    //Allocating and copying memory to GPU//
    Particle* d_particles;
    cudaMalloc(&d_particles , N * sizeof(Particle));
    cudaMemcpy(d_particles , h_particles , N * sizeof(Particle), cudaMemcpyHostToDevice);

    //Allocating memory for cell count and particle indices inside the cell//
    int* d_cell_counts;
    int* d_cell_particle_indices;
    cudaMalloc(&d_cell_counts , num_cells * sizeof(int));
    cudaMalloc(&d_cell_particle_indices , num_cells * Max_particles_per_cell * sizeof(int));
    

    /*Initialisation of glfw*/
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW\n";
        return -1;
    }

    /*Setting up the window*/
    GLFWwindow* window = glfwCreateWindow(800, 800, "MPCD Fluid", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    
    /*intitialising glew*/
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to init GLEW\n";
        return -1;
    }

    /*Declaring size of point particle*/
    glPointSize(8.0f);
    glEnable(GL_PROGRAM_POINT_SIZE);


    /*Main loop for drawing and writing visualising actions*/
    while (!glfwWindowShouldClose(window)) {

        /*Main loop of the simulation*/
        stream_particles<<<blocks_for_particles, threads_per_block>>>(d_particles, N, dt, Lx, Ly);
        cudaDeviceSynchronize();

        cudaMemset(d_cell_counts , 0 , num_cells * sizeof(int));   //Clearing cell's previous data//

        assign_particles<<<blocks_for_particles, threads_per_block>>>(d_particles, cell_size, d_cell_counts, d_cell_particle_indices, N, Max_particles_per_cell);
        cudaDeviceSynchronize();

        collide_particles<<<blocks_for_cells, threads_per_block>>>(d_particles, d_cell_counts, d_cell_particle_indices, num_cells, Max_particles_per_cell);
        cudaDeviceSynchronize();


        /*Drawing particles and setting the background*/
        glClearColor(0.1f, 0.1f, 0.2f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glBegin(GL_POINTS);

        normalise<<<blocks_for_particles, threads_per_block>>>(d_particles, Lx, Ly);
        cudaDeviceSynchronize();

        glEnd();
        

        glfwSwapBuffers(window);
        glfwPollEvents();

        /*FPS*/
        this_thread::sleep_for(chrono::milliseconds(1));

    }

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;

}
