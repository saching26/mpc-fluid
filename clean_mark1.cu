#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>
#include <curand_kernel.h>
#include <fstream>
#include <random>
#include <cmath>

using namespace std;

const int pho= 10;
const int cell_size = 1;
const float Lx = 40.0f * cell_size;
const float Ly = 40.0f * cell_size;
const int cells_x = Lx/cell_size;
const int cells_y = Ly/cell_size;
const int num_cells = cells_x * cells_y;
// const int Max_particles_per_cell = ((N/num_cells) * 1.5);
const int N = num_cells * pho;
// const int N_colloids = 1;
// const float v_max = 10.0f;
// const int gridx = 100;
// const int gridy = 100;

// const int cells_x = Lx/cell_size;
// const int cells_y = Ly/cell_size;
// const int num_cells = cells_x * cells_y;
const int Max_particles_per_cell = ((N/num_cells) * 1.5);
const int threads_per_block = 256;
const int threads_per_block_beads = 35;
const int blocks_for_particles = (N + threads_per_block - 1) / threads_per_block;
const int blocks_for_cells = (num_cells + threads_per_block - 1) / threads_per_block;
const float pi = 3.14159265358979323846264338327950288419716939937510f;
const int timesteps = 5000;
const int N_runs = 50; // Number of independent runs for averaging
const float m = 1.0f;
const float M = 10.0f * m;
const float R = 3.0f * cell_size;
// const float hair_breadth = 0.5f * cell_size;
const int N_beads = 45; 
const int Max_beads_per_cell = N_beads + 10;
const float least_theta = 2 * pi / (N_beads-1);
const float KT = 1.0f;  // root KT = most probable speed //
const float bin_size = 0.25f;
const int bin = (int)ceil((sqrt(KT / m)) * 6.0f / bin_size);
const float k = 5000.0f;
const float t0 = sqrtf(m*(cell_size*cell_size) / KT);
const float dt = 0.01f * t0;
const int blocks_for_beads = (N_beads + threads_per_block_beads - 1) / threads_per_block_beads;
const float LJ_epsilon = 1.0f; // or whatever value you want
const float LJ_sigma = 2.0f * R;   // set to bead size or similar
const float LJ_cutoff = 2.5f * LJ_sigma;


struct Particle{
    float x,y;
    float vx,vy;
    float vx_rand, vy_rand;
};

struct Bead{
    float X,Y;
    float VX,VY;
    float VX_rand, VY_rand;
    float dummy_VX, dummy_VY;    
};


__global__ void dummyVELOCITY(Bead* beads, float dt){    

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (N_beads)) return;

    if (j == (N_beads - 1)){

        float Fx_centre_bead = 0.0f;
        float Fy_centre_bead = 0.0f;
        for (int i = 0; i < (N_beads - 1); i++){ 

            float R_cent = sqrtf((beads[i].X - beads[j].X)*(beads[i].X - beads[j].X) + (beads[i].Y - beads[j].Y)*(beads[i].Y - beads[j].Y));
            float Fx_cent = -k*(1 - (R/R_cent))*(beads[j].X - beads[i].X);
            float Fy_cent = -k*(1 - (R/R_cent))*(beads[j].Y - beads[i].Y);

            Fx_centre_bead += Fx_cent;
            Fy_centre_bead += Fy_cent;
        }
        beads[j].dummy_VX = 0.5f*(Fx_centre_bead/M)*dt;
        beads[j].dummy_VY = 0.5f*(Fy_centre_bead/M)*dt;
    }

    else{
        int j_cent = N_beads - 1;
        int j_post = (j+1)%(N_beads - 1);
        int j_pre = (((j-1)%(N_beads - 1)) +  N_beads - 1)%(N_beads - 1);

        float a0 = (j_pre)*2*pi/(N_beads - 1), a1 = (j)*2*pi/(N_beads - 1), a2 = (j_post)*2*pi/(N_beads - 1);

        float r0_pre = sqrtf((R*sinf(a1) - R*sinf(a0))*(R*sinf(a1) - R*sinf(a0)) + (R*cosf(a1) - R*cosf(a0))*(R*cosf(a1) - R*cosf(a0)));
        float r0_post = sqrtf((R*sinf(a2) - R*sinf(a0))*(R*sinf(a2) - R*sinf(a0)) + (R*cosf(a2) - R*cosf(a0))*(R*cosf(a2) - R*cosf(a0)));
        float r0_cent = R;

        float r_pre = sqrtf((beads[j].X - beads[j_pre].X)*(beads[j].X - beads[j_pre].X) + (beads[j].Y - beads[j_pre].Y)*(beads[j].Y - beads[j_pre].Y));
        float r_post = sqrtf((beads[j].X - beads[j_post].X)*(beads[j].X - beads[j_post].X) + (beads[j].Y - beads[j_post].Y)*(beads[j].Y - beads[j_post].Y));
        float r_cent = sqrtf((beads[j].X - beads[j_cent].X)*(beads[j].X - beads[j_cent].X) + (beads[j].Y - beads[j_cent].Y)*(beads[j].Y - beads[j_cent].Y));

        float fx_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].X - beads[j_pre].X);
        float fy_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].Y - beads[j_pre].Y);

        float fx_post = -k*(1 - (r0_post/r_post))*(beads[j].X - beads[j_post].X);
        float fy_post = -k*(1 - (r0_post/r_post))*(beads[j].Y - beads[j_post].Y);

        float fx_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].X - beads[j_cent].X);
        float fy_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].Y - beads[j_cent].Y);

        float fx = fx_pre + fx_post + fx_cent;
        float fy = fy_pre + fy_post + fy_cent;
        
        // Add Lennard-Jones wall forces based on individual bead positions
        // Left wall (x=0)
        float rL = beads[j].X;  // Distance of THIS bead from left wall
        if (rL < LJ_cutoff && rL > 0.1f) {  // Avoid division by zero
            float srL6 = powf(LJ_sigma / rL, 6);
            float forceL = 24 * LJ_epsilon * (2 * srL6 * srL6 - srL6) / rL;
            fx += forceL;
        }
        // Right wall (x=Lx)
        float rR = Lx - beads[j].X;  // Distance of THIS bead from right wall
        if (rR < LJ_cutoff && rR > 0.1f) {
            float srR6 = powf(LJ_sigma / rR, 6);
            float forceR = -24 * LJ_epsilon * (2 * srR6 * srR6 - srR6) / rR;  // Negative for right wall
            fx += forceR;
        }
        // Bottom wall (y=0)
        float rB = beads[j].Y;  // Distance of THIS bead from bottom wall
        if (rB < LJ_cutoff && rB > 0.1f) {
            float srB6 = powf(LJ_sigma / rB, 6);
            float forceB = 24 * LJ_epsilon * (2 * srB6 * srB6 - srB6) / rB;
            fy += forceB;
        }
        // Top wall (y=Ly)
        float rT = Ly - beads[j].Y;  // Distance of THIS bead from top wall
        if (rT < LJ_cutoff && rT > 0.1f) {
            float srT6 = powf(LJ_sigma / rT, 6);
            float forceT = -24 * LJ_epsilon * (2 * srT6 * srT6 - srT6) / rT;  // Negative for top wall    
            fy += forceT;  
        }

        beads[j].dummy_VX = 0.5f*(fx/M)*dt;
        beads[j].dummy_VY = 0.5f*(fy/M)*dt;
    }

    
}

__global__ void compute_colloid_COM(Bead* beads, float* CX, float* CY){
    
    // Initialize COM to zero (only one thread needs to do this)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        CX[0] = 0.0f;
        CY[0] = 0.0f;
    }
    __syncthreads();
    
    // Each thread processes a subset of beads
    float local_cx = 0.0f;
    float local_cy = 0.0f;
    
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < (N_beads); j += gridDim.x * blockDim.x) {
        local_cx += beads[j].X;
        local_cy += beads[j].Y;
    }
    
    // Use shared memory for reduction within each block
    __shared__ float shared_cx[256];
    __shared__ float shared_cy[256];
    
    shared_cx[threadIdx.x] = local_cx;
    shared_cy[threadIdx.x] = local_cy;
    __syncthreads();
    
    // Reduction within block
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_cx[threadIdx.x] += shared_cx[threadIdx.x + stride];
            shared_cy[threadIdx.x] += shared_cy[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Only one thread per block writes to global memory
    if (threadIdx.x == 0) {
        atomicAdd(CX, shared_cx[0]);
        atomicAdd(CY, shared_cy[0]);
    }
    __syncthreads();
    
    // Only one thread divides to get the final COM
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        CX[0] /= (N_beads);
        CY[0] /= (N_beads);
    }
}


// __global__ void checkPOS(Particle* particles, float* CX, float* CY){

//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= N) return;

//     float dx = particles[i].x - CX[0];
//     float dy = particles[i].y - CY[0];

//     if ( (dx*dx + dy*dy) <= (R*R) ) {
//         float angle = atan2f(dy, dx);  
//         particles[i].x = CX[0] + R*(cosf(angle)) + 0.01*(hair_breadth);
//         particles[i].y = CY[0] + R*(sinf(angle)) + 0.01*(hair_breadth);
//     }
// }

__global__ void initial_colloids_velocities(Bead* beads){

    // CX = Lx / 2;
    // Cy = Ly / 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_beads) return;

    float sigma_prime = sqrtf(KT / M);
    
    curandState state;
    // Ensure unique seeds per thread; clock64() alone can cause correlations if threads are too close in time
    curand_init(clock64() + i, 0, 0, &state);  // More unique seed 

    beads[i].VX = curand_normal(&state) * sigma_prime;
    beads[i].VY = curand_normal(&state) * sigma_prime;
}

__global__ void stream_colloids(Bead* beads, Particle* particles, float dt){
    
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (N_beads)) return;

    if (j == (N_beads - 1)){

        float Fx_centre_bead = 0.0f;
        float Fy_centre_bead = 0.0f;
        for (int i = 0; i < (N_beads - 1); i++){ 

            float R_cent = sqrtf((beads[i].X - beads[j].X)*(beads[i].X - beads[j].X) + (beads[i].Y - beads[j].Y)*(beads[i].Y - beads[j].Y));
            float Fx_cent = -k*(1 - (R/R_cent))*(beads[j].X - beads[i].X);
            float Fy_cent = -k*(1 - (R/R_cent))*(beads[j].Y - beads[i].Y);

            Fx_centre_bead += Fx_cent;
            Fy_centre_bead += Fy_cent;
        }
        beads[j].X += beads[j].VX * dt + 0.5f*(Fx_centre_bead/M)*dt*dt;
        beads[j].Y += beads[j].VY * dt + 0.5f*(Fy_centre_bead/M)*dt*dt;
    }

    else{
        int j_cent = N_beads - 1;
        int j_post = (j+1)%(N_beads - 1);
        int j_pre = (((j-1)%(N_beads - 1)) +  N_beads - 1)%(N_beads - 1);

        float a0 = (j_pre)*2*pi/(N_beads - 1), a1 = (j)*2*pi/(N_beads - 1), a2 = (j_post)*2*pi/(N_beads - 1);

        float r0_pre = sqrtf((R*sinf(a1) - R*sinf(a0))*(R*sinf(a1) - R*sinf(a0)) + (R*cosf(a1) - R*cosf(a0))*(R*cosf(a1) - R*cosf(a0)));
        float r0_post = sqrtf((R*sinf(a2) - R*sinf(a0))*(R*sinf(a2) - R*sinf(a0)) + (R*cosf(a2) - R*cosf(a0))*(R*cosf(a2) - R*cosf(a0)));
        float r0_cent = R;

        float r_pre = sqrtf((beads[j].X - beads[j_pre].X)*(beads[j].X - beads[j_pre].X) + (beads[j].Y - beads[j_pre].Y)*(beads[j].Y - beads[j_pre].Y));
        float r_post = sqrtf((beads[j].X - beads[j_post].X)*(beads[j].X - beads[j_post].X) + (beads[j].Y - beads[j_post].Y)*(beads[j].Y - beads[j_post].Y));
        float r_cent = sqrtf((beads[j].X - beads[j_cent].X)*(beads[j].X - beads[j_cent].X) + (beads[j].Y - beads[j_cent].Y)*(beads[j].Y - beads[j_cent].Y));

        float fx_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].X - beads[j_pre].X);
        float fy_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].Y - beads[j_pre].Y);

        float fx_post = -k*(1 - (r0_post/r_post))*(beads[j].X - beads[j_post].X);
        float fy_post = -k*(1 - (r0_post/r_post))*(beads[j].Y - beads[j_post].Y);

        float fx_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].X - beads[j_cent].X);
        float fy_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].Y - beads[j_cent].Y);

        float fx = fx_pre + fx_post + fx_cent;
        float fy = fy_pre + fy_post + fy_cent;
        
        // Add Lennard-Jones wall forces based on individual bead positions
        // Left wall (x=0)
        float rL = beads[j].X;  // Distance of THIS bead from left wall
        if (rL < LJ_cutoff && rL > 0.1f) {  // Avoid division by zero
            float srL6 = powf(LJ_sigma / rL, 6);
            float forceL = 24 * LJ_epsilon * (2 * srL6 * srL6 - srL6) / rL;
            fx += forceL;
        }
        // Right wall (x=Lx)
        float rR = Lx - beads[j].X;  // Distance of THIS bead from right wall
        if (rR < LJ_cutoff && rR > 0.1f) {
            float srR6 = powf(LJ_sigma / rR, 6);
            float forceR = -24 * LJ_epsilon * (2 * srR6 * srR6 - srR6) / rR;  // Negative for right wall
            fx += forceR;
        }
        // Bottom wall (y=0)
        float rB = beads[j].Y;  // Distance of THIS bead from bottom wall
        if (rB < LJ_cutoff && rB > 0.1f) {
            float srB6 = powf(LJ_sigma / rB, 6);
            float forceB = 24 * LJ_epsilon * (2 * srB6 * srB6 - srB6) / rB;
            fy += forceB;
        }
        // Top wall (y=Ly)
        float rT = Ly - beads[j].Y;  // Distance of THIS bead from top wall
        if (rT < LJ_cutoff && rT > 0.1f) {
            float srT6 = powf(LJ_sigma / rT, 6);
            float forceT = -24 * LJ_epsilon * (2 * srT6 * srT6 - srT6) / rT;  // Negative for top wall    
            fy += forceT;  
        }

        beads[j].X += beads[j].VX * dt + 0.5f*(fx/M)*dt*dt;
        beads[j].Y += beads[j].VY * dt + 0.5f*(fy/M)*dt*dt;
    }


}


__global__ void stream_particles(Particle* particles, float dt){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    particles[i].x += particles[i].vx * dt;
    particles[i].y += particles[i].vy * dt;

    if (particles[i].x <= 0) particles[i].x += Lx;
    if (particles[i].x >= Lx) particles[i].x -= Lx;
    if (particles[i].y <= 0) particles[i].y += Ly;
    if (particles[i].y >= Ly) particles[i].y -= Ly;

}


__global__ void assign_particles(Particle* particles, int* cell_counts, int* cell_particle_indices, float shiftx, float shifty){

    int i = blockIdx.x * blockDim.x  + threadIdx.x;  //thread for a particle//

    if (i >= N) return;   //bound check//

    //modified position//
    float mod_posx = particles[i].x + shiftx;
    float mod_posy = particles[i].y + shifty;
    
    //Boundary conditions//
    if (mod_posx <= 0) mod_posx += Lx;
    if (mod_posx >= Lx) mod_posx -= Lx;
    if (mod_posy <= 0) mod_posy += Ly;
    if (mod_posy >= Ly) mod_posy -= Ly;

    //getting cell index//
    int cellx = static_cast<int>(mod_posx / cell_size);
    int celly = static_cast<int>(mod_posy / cell_size);
    int cell_id = celly * cells_x + cellx;


    //particle id in a cell//
    int offset = atomicAdd(&cell_counts[cell_id], 1);

    if (offset >= Max_particles_per_cell) return;

    cell_particle_indices[cell_id * Max_particles_per_cell + offset] = i;
}

__global__ void assign_colloids(Bead* beads, float shiftx, float shifty, int* bead_counts, int* cell_bead_indices){

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N_beads) return;

    float MOD_POSX = beads[j].X + shiftx;
    float MOD_POSY = beads[j].Y + shifty;

    //Boundary conditions//
    if (MOD_POSX <= 0) MOD_POSX += Lx;
    if (MOD_POSX >= Lx) MOD_POSX -= Lx;
    if (MOD_POSY <= 0) MOD_POSY += Ly;
    if (MOD_POSY >= Ly) MOD_POSY -= Ly;

    int CELLX = static_cast<int>(MOD_POSX / cell_size);
    int CELLY = static_cast<int>(MOD_POSY / cell_size);
    int CELL_ID = CELLY * cells_x + CELLX;

    int OFFSET = atomicAdd(&bead_counts[CELL_ID], 1);

    if (OFFSET >= Max_beads_per_cell) return;

    cell_bead_indices[CELL_ID * Max_beads_per_cell + OFFSET] = j;
}


__global__ void generate_random_velocities_particles(Particle* particles) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float sigma = sqrtf(KT / m);

    curandState state;
    // Ensure unique seeds per thread; clock64() alone can cause correlations if threads are too close in time
    curand_init(clock64() + i, 0, 0, &state);  // More unique seed 

    particles[i].vx_rand = curand_normal(&state) * sigma;
    particles[i].vy_rand = curand_normal(&state) * sigma;   
}

__global__ void generate_random_velocities_beads(Bead* beads){

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N_beads) return;

    float sigma_prime = sqrtf(KT / M);

    curandState state;
    // Ensure unique seeds per thread; clock64() alone can cause correlations if threads are too close in time
    curand_init(clock64() + j, 0, 0, &state);  // More unique seed 

    beads[j].VX_rand = curand_normal(&state) * sigma_prime;
    beads[j].VY_rand = curand_normal(&state) * sigma_prime;
      
}


__global__ void initial_velocities(Particle* particles){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float sigma = sqrtf(KT / m);

    curandState state;
    // Ensure unique seeds per thread; clock64() alone can cause correlations if threads are too close in time
    curand_init(clock64() + i, 0, 0, &state); 

    particles[i].vx = curand_normal(&state) * sigma;
    particles[i].vy = curand_normal(&state) * sigma;
}

// __global__ void initial_velocities_beads(Bead* beads){

//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= N_beads) return;

//     float sigma = sqrtf(KT / M);

//     curandState state;
//     // Ensure unique seeds per thread; clock64() alone can cause correlations if threads are too close in time
//     curand_init(clock64() + i, 0, 0, &state); 

//     beads[i].VX = curand_normal(&state) * sigma;
//     beads[i].VY = curand_normal(&state) * sigma;
// }


__global__ void collide_particles(Particle* particles, Bead* beads, int* cell_counts, int* bead_counts, int* cell_particle_indices, int* cell_bead_indices){

    int cell_id = blockIdx.x * blockDim.x + threadIdx.x; //assigning wach thread to each cell//
    if (cell_id >= num_cells) return; //bound check

    int count = cell_counts[cell_id]; //cell count
    int b_count = bead_counts[cell_id];

    if (count <= 0) return; //bound check

    //Getting centre of mass velocity//
    float vcmx = 0.0f, vcmy = 0.0f, VCMX = 0.0f, VCMY = 0.0f, vcx=0.0f, vcy=0.0f;
    for (int i = 0; i<count; i++){
        int particle_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        // Bounds checking
        if (particle_id >= 0 && particle_id < N) {
            vcmx += m * particles[particle_id].vx;
            vcmy += m * particles[particle_id].vy;  
        }
    }
    for (int j=0; j<b_count; j++){
        int bead_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        // Bounds checking
        if (bead_id >= 0 && bead_id < N_beads) {
            VCMX += M * beads[bead_id].VX;
            VCMY += M * beads[bead_id].VY;
        }
    }
    vcx = (vcmx + VCMX)/(m*count + M*b_count);
    vcy = (vcmy + VCMY)/(m*count + M*b_count);

    //Getting the centre of mass coordinate//
    float cmx = 0.0f, cmy = 0.0f, CMX = 0.0f, CMY = 0.0f, cx=0.0f, cy=0.0f;
    for (int i=0; i<count; i++){
        int p_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        // Bounds checking
        if (p_id >= 0 && p_id < N) {
            cmx += m * particles[p_id].x;
            cmy += m * particles[p_id].y;
        }
    }
    for (int j=0; j<b_count; j++){
        int bead_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        // Bounds checking
        if (bead_id >= 0 && bead_id < N_beads) {
            CMX += M * beads[bead_id].X;
            CMY += M * beads[bead_id].Y;
        }
    }
    cx = (cmx + CMX)/(m*count + M*b_count);
    cy = (cmy + CMY)/(m*count + M*b_count);

    //Getting the average of random velocites//
    float vcmx_rand = 0.0f, vcmy_rand = 0.0f, VCMX_RAND = 0.0f, VCMY_RAND = 0.0f, vcx_rand=0.0f, vcy_rand=0.0f;
    for (int i = 0; i<count; i++){
        int p_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        // Bounds checking
        if (p_id >= 0 && p_id < N) {
            vcmx_rand += m * particles[p_id].vx_rand;
            vcmy_rand += m * particles[p_id].vy_rand;
        }
    }
    for (int j = 0; j<b_count; j++){
        int b_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        // Bounds checking
        if (b_id >= 0 && b_id < N_beads) {
            VCMX_RAND += M * beads[b_id].VX_rand;
            VCMY_RAND += M * beads[b_id].VY_rand;
        }
    }
    vcx_rand = (vcmx_rand + VCMX_RAND)/(m*count + M*b_count);
    vcy_rand = (vcmy_rand + VCMY_RAND)/(m*count + M*b_count);

    //Getting the moment of intertia tensor matrix//
    // float I11=0.0f, I12=0.0f, I13 = 0.0f, I22=0.0f, I23 = 0.0f;
    // float I31 = I13;
    // float I32 = I23;
    float cross = 0.0f, moment_inertia1 = 0.0f, moment_inertia2 = 0.0f, CROSS=0.0f;

    for (int i=0; i<count; i++){
        int p_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        // Bounds checking
        if (p_id >= 0 && p_id < N) {
            float relx = particles[p_id].x - cx;
            float rely = particles[p_id].y - cy;
            cross += relx * (particles[p_id].vy - particles[p_id].vy_rand) - rely * (particles[p_id].vx - particles[p_id].vx_rand);
            moment_inertia1 += m * ((relx * relx) + (rely * rely));
            // //Matrix elements//
            // I11 += rely * rely; 
            // I12 += (-1 * relx * rely); 
            // I22 += relx * relx;
        }
    }
    for (int j=0; j<b_count; j++){
        int b_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        // Bounds checking
        if (b_id >= 0 && b_id < N_beads) {
            float relx = beads[b_id].X - cx;
            float rely = beads[b_id].Y - cy;

            CROSS += relx * (beads[b_id].VY - beads[b_id].VY_rand) - rely * (beads[b_id].VX - beads[b_id].VX_rand);
            moment_inertia2 += M * ((relx * relx) + (rely * rely));
            // //Matrix elements//
            // I11 += rely * rely; 
            // I12 += (-1 * relx * rely); 
            // I22 += relx * relx;
        }
    }
    float total_moment_inertia = moment_inertia1 + moment_inertia2;
    float final_cross = 0.0f;
    if (total_moment_inertia > 1e-10f) {
        final_cross = (m*cross + M*CROSS) / total_moment_inertia;
    }    
    // I11 = m_particle * I11;
    // I12 = m_particle * I12;
    // float I21 = I12;
    // I22 = m_particle * I22;
    // float I33 = I11 + I22;

    // //Getting the matrix determinant and matrix inverse//
    // float det_I = I11 * ((I22 * I33) - (I23 * I32)) - I21 * ((I12 * I33) - (I32 * I13)) + I31 * ((I12 * I23) - (I22 * I13));
    // float adj_I11 = ((I22 * I33) - (I23 * I32))/det_I, adj_I12 = -1 * ((I12 * I33) - (I32 * I13)) / det_I, adj_I13 = ((I12 * I23) - (I22 * I13)) / det_I, adj_I21 = -1 * ((I21 * I33) - (I31 * I23)) / det_I, adj_I22 = ((I11 * I33) - (I31 * I13)) / det_I;
    // float adj_I23 = -1 * ((I11 * I23) - (I21 * I13)) / det_I, adj_I31 = ((I21 * I32) - (I31 * I22)) / det_I, adj_I32 = -1 * ((I11 * I32) - (I31 * I12)) / det_I;
    // float adj_I33 = ((I11 * I22) - (I21 * I12)) / det_I;


    //Final Collision line//
    for (int i=0; i<count; i++){
        int p_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        
        // Bounds checking
        if (p_id >= 0 && p_id < N) {
            // float relative_X = particles[p_id].x - CX;
            // float relative_Y = particles[p_id].y - CY;

            // float min_dist = 1e10f;
            // int min_index = -1;
            // if (((relative_X * relative_X) + (relative_Y * relative_Y)) >= (R*R)) && (((relative_X * relative_X) + (relative_Y * relative_Y)) <= powf(R+(hair_breadth/1000), 2)){
            //     for (int j=0; j<b_count; j++){
            //         int b_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
            //         float dx = particles[p_id].x - beads[b_id].X;
            //         float dy = particles[p_id].y - beads[b_id].Y;
            //         if ((dx*dx + dy*dy) < (min_dist*min_dist)){
            //             min_dist = dx*dx + dy*dy;
            //             min_index = b_id;
            //         }
            //     }
            //     particles[p_id].vx = 2*(colooids[0].beads[min_index].VX) - particles[p_id].vx;
            //     particles[p_id].vy = 2*(colooids[0].beads[min_index].VY) - particles[p_id].vy;

            // }

           
            float relx = particles[p_id].x - cx;
            float rely = particles[p_id].y - cy;

            float godx = -1 * (rely) * (final_cross);
            float gody = (relx) * (final_cross);
        
            particles[p_id].vx = vcx + particles[p_id].vx_rand - vcx_rand + godx;
            particles[p_id].vy = vcy + particles[p_id].vy_rand - vcy_rand + gody;       
        }
    }

    for (int j=0; j<b_count; j++){

        int b_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        
        // Bounds checking
        if (b_id >= 0 && b_id < N_beads) {
            float relx = beads[b_id].X - cx;
            float rely = beads[b_id].Y - cy;
        
            float godx = -1 * (rely) * (final_cross);
            float gody = (relx) * (final_cross);

            beads[b_id].VX = vcx + beads[b_id].VX_rand - vcx_rand + godx;
            beads[b_id].VY = vcy + beads[b_id].VY_rand - vcy_rand + gody;      
        }
    }    

    // //Generate random orientation per cell (+90 or -90)//
    // int seed = cell_id; // could include time or frame count later
    // curandState state;
    // curand_init(seed, 0, 0, &state);
    // int sign = (curand(&state) & 1) ? 1 : -1;

    // //Velocity Rotation and rescaling velocities//
    // for (int i = 0; i<count; i++){
    //     int particle_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
    //     float v_relx = particles[particle_id].vx - vcmx;
    //     float v_rely = particles[particle_id].vy - vcmy;

    //     float v_rotx, v_roty;
    //     float theta = angle * pi / 180;

    //     if (sign>0){
    //         v_rotx = v_relx * cosf(theta) - v_rely * sinf(theta);
    //         v_roty = v_relx * sinf(theta) + v_rely * cosf(theta);
    //     } else {
    //         v_rotx = v_relx * cosf(theta) + v_rely * sinf(theta);
    //         v_roty = -v_relx * sinf(theta) + v_rely * cosf(theta);
    //     }

    //     v_rotx *= scale_factor;
    //     v_roty *= scale_factor;
 
    //     particles[particle_id].vx = vcmx + v_rotx;
    //     particles[particle_id].vy = vcmy + v_roty;
    // }

}

__global__ void collide_beads(Bead* beads, float dt){
    
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == (N_beads - 1)){

        float Fx_centre_bead = 0.0f;
        float Fy_centre_bead = 0.0f;
        for (int i = 0; i < (N_beads - 1); i++){ 

            float R_cent = sqrtf((beads[i].X - beads[j].X)*(beads[i].X - beads[j].X) + (beads[i].Y - beads[j].Y)*(beads[i].Y - beads[j].Y));
            float Fx_cent = -k*(1 - (R/R_cent))*(beads[j].X - beads[i].X);
            float Fy_cent = -k*(1 - (R/R_cent))*(beads[j].Y - beads[i].Y);

            Fx_centre_bead += Fx_cent;
            Fy_centre_bead += Fy_cent;
        }
        beads[j].VX += beads[j].dummy_VX + 0.5f*(Fx_centre_bead/M)*dt;
        beads[j].VY += beads[j].dummy_VY + 0.5f*(Fy_centre_bead/M)*dt;  
    }      

    else{
        int j_cent = N_beads - 1;
        int j_post = (j+1)%(N_beads - 1);
        int j_pre = (((j-1)%(N_beads - 1)) +  N_beads - 1)%(N_beads - 1);

        float a0 = (j_pre)*2*pi/(N_beads - 1), a1 = (j)*2*pi/(N_beads - 1), a2 = (j_post)*2*pi/(N_beads - 1);

        float r0_pre = sqrtf((R*sinf(a1) - R*sinf(a0))*(R*sinf(a1) - R*sinf(a0)) + (R*cosf(a1) - R*cosf(a0))*(R*cosf(a1) - R*cosf(a0)));
        float r0_post = sqrtf((R*sinf(a2) - R*sinf(a0))*(R*sinf(a2) - R*sinf(a0)) + (R*cosf(a2) - R*cosf(a0))*(R*cosf(a2) - R*cosf(a0)));
        float r0_cent = R;

        float r_pre = sqrtf((beads[j].X - beads[j_pre].X)*(beads[j].X - beads[j_pre].X) + (beads[j].Y - beads[j_pre].Y)*(beads[j].Y - beads[j_pre].Y));
        float r_post = sqrtf((beads[j].X - beads[j_post].X)*(beads[j].X - beads[j_post].X) + (beads[j].Y - beads[j_post].Y)*(beads[j].Y - beads[j_post].Y));
        float r_cent = sqrtf((beads[j].X - beads[j_cent].X)*(beads[j].X - beads[j_cent].X) + (beads[j].Y - beads[j_cent].Y)*(beads[j].Y - beads[j_cent].Y));

        float fx_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].X - beads[j_pre].X);
        float fy_pre = -k*(1 - (r0_pre/r_pre))*(beads[j].Y - beads[j_pre].Y);

        float fx_post = -k*(1 - (r0_post/r_post))*(beads[j].X - beads[j_post].X);
        float fy_post = -k*(1 - (r0_post/r_post))*(beads[j].Y - beads[j_post].Y);

        float fx_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].X - beads[j_cent].X);
        float fy_cent = -k*(1 - (r0_cent/r_cent))*(beads[j].Y - beads[j_cent].Y);

        float fx = fx_pre + fx_post + fx_cent;
        float fy = fy_pre + fy_post + fy_cent;
        
        // Add Lennard-Jones wall forces based on individual bead positions
        // Left wall (x=0)
        float rL = beads[j].X;  // Distance of THIS bead from left wall
        if (rL < LJ_cutoff && rL > 0.1f) {  // Avoid division by zero
            float srL6 = powf(LJ_sigma / rL, 6);
            float forceL = 24 * LJ_epsilon * (2 * srL6 * srL6 - srL6) / rL;
            fx += forceL;
        }
        // Right wall (x=Lx)
        float rR = Lx - beads[j].X;  // Distance of THIS bead from right wall
        if (rR < LJ_cutoff && rR > 0.1f) {
            float srR6 = powf(LJ_sigma / rR, 6);
            float forceR = -24 * LJ_epsilon * (2 * srR6 * srR6 - srR6) / rR;  // Negative for right wall
            fx += forceR;
        }
        // Bottom wall (y=0)
        float rB = beads[j].Y;  // Distance of THIS bead from bottom wall
        if (rB < LJ_cutoff && rB > 0.1f) {
            float srB6 = powf(LJ_sigma / rB, 6);
            float forceB = 24 * LJ_epsilon * (2 * srB6 * srB6 - srB6) / rB;
            fy += forceB;
        }
        // Top wall (y=Ly)
        float rT = Ly - beads[j].Y;  // Distance of THIS bead from top wall
        if (rT < LJ_cutoff && rT > 0.1f) {
            float srT6 = powf(LJ_sigma / rT, 6);
            float forceT = -24 * LJ_epsilon * (2 * srT6 * srT6 - srT6) / rT;  // Negative for top wall    
            fy += forceT;  
        }
        beads[j].VX += beads[j].dummy_VX + 0.5f*(fx/M)*dt;
        beads[j].VY += beads[j].dummy_VY + 0.5f*(fy/M)*dt;
    }

}

__global__ void logfile(Particle* particles, float* logv, int timestep){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int log_index = timestep * N + i;
    logv[log_index] = sqrtf((particles[i].vx)*(particles[i].vx) + (particles[i].vy)*(particles[i].vy));
}

__global__ void log_bin(Particle* particles, float* logv, int* histogram, int timestep, int bin){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int bin_id = (int)floor(logv[timestep * N + i] / bin_size); 
    
    // Bounds checking to prevent out-of-bounds access
    // if (bin_id >= 0 && bin_id < bin) {
    atomicAdd(&histogram[bin_id], 1);
    // } else {
    //     // Count out-of-bounds particles for debugging
    //     printf("Out of bounds: bin_id=%d, speed=%f, bin_size=%f\n", bin_id, logv[timestep * N + i], bin_size);
    // }
   
}

__global__ void calculate_cell_momentum(Particle* particles, Bead* beads, int* cell_counts, int* bead_counts, int* cell_particle_indices, int* cell_bead_indices, float* cell_momentum_x, float* cell_momentum_y, int target_cell_id){
    
    int cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id != target_cell_id) return; // Only process the target cell
    
    int count = cell_counts[cell_id];
    int b_count = bead_counts[cell_id];
    
    float total_momentum_x = 0.0f;
    float total_momentum_y = 0.0f;
    
    // Calculate momentum from particles in this cell
    for (int i = 0; i < count; i++){
        int particle_id = cell_particle_indices[cell_id * Max_particles_per_cell + i];
        if (particle_id >= 0 && particle_id < N) {
            total_momentum_x += m * particles[particle_id].vx;
            total_momentum_y += m * particles[particle_id].vy;
        }
    }
    
    // Calculate momentum from beads in this cell
    for (int j = 0; j < b_count; j++){
        int bead_id = cell_bead_indices[cell_id * Max_beads_per_cell + j];
        if (bead_id >= 0 && bead_id < N_beads) {
            total_momentum_x += M * beads[bead_id].VX;
            total_momentum_y += M * beads[bead_id].VY;
        }
    }
    
    // Store the total momentum for this cell
    cell_momentum_x[0] = total_momentum_x;
    cell_momentum_y[0] = total_momentum_y;
}


int main(){
    //creating objects on CPU//
    Particle* h_particles = new Particle[N];
    Bead* h_beads = new Bead[N_beads];

    float* h_logv = new float[N * timesteps];
    float* h_log_mean = new float[timesteps];
    int* h_histogram = new int[bin];
    // float* h_CX = new float;
    // float* h_CY = new float;
    // float* h_MSD = new float[timesteps];
    // float* h_MSD_all = new float[N_runs * timesteps]; // Store MSD for all runs
    // float* h_cell_momentum_x = new float;
    // float* h_cell_momentum_y = new float;
    
    // Open LAMMPS trajectory file for OVITO visualization
    ofstream lmp_traj("colloid.lammpstrj");
    
    // Open momentum log file (per-run data; we will write run 0 only to avoid duplicates)
    // ofstream momentum_log("cell_momentum_log.txt");
    // momentum_log << "timestep\ttime\tmomentum_x\tmomentum_y\n";

    // Allocate accumulators for averaging x-component of total momentum over runs
    // float* h_mom_x_sum = new float[timesteps];
    // for (int t = 0; t < timesteps; t++) h_mom_x_sum[t] = 0.0f;

    // for (int run = 0; run < N_runs; run++) {
        mt19937 rng(random_device{}());
        uniform_real_distribution<float> dist(0.0f, 1.0f);

        h_beads[N_beads - 1].X = Lx/2;
        h_beads[N_beads - 1].Y = Ly/2;

        for (int j=0; j < (N_beads - 1); j++){
            float angle = least_theta * j;
            h_beads[j].X = h_beads[N_beads - 1].X + R * (sinf(angle));
            h_beads[j].Y = h_beads[N_beads - 1].Y + R * (cosf(angle));
        }

        for (int i = 0; i < N; i++) {
            h_particles[i].x = dist(rng) * Lx;
            h_particles[i].y = dist(rng) * Ly;

            // float dx = h_particles[i].x - (Lx/2);
            // float dy = h_particles[i].y - (Ly/2);

            // if ((dx*dx + dy*dy) < (R*R)) {
            //     float random_angle = dist(rng) * (2*pi);
            //     float random_x = (hair_breadth * cosf(random_angle)) * (dist(rng));
            //     float random_y = (hair_breadth * sinf(random_angle)) * (dist(rng));
            //     h_particles[i].x = (R * cosf(random_angle)) + random_x;
            //     h_particles[i].y = (R * sinf(random_angle)) + random_y;
            // }
        }
        
        //Memory allocation in GPU//
        Particle* d_particles;
        cudaMalloc(&d_particles , N * sizeof(Particle));
        cudaMemcpy(d_particles , h_particles , N * sizeof(Particle), cudaMemcpyHostToDevice);

        Bead* d_beads;
        cudaMalloc(&d_beads, N_beads * sizeof(Bead));
        cudaMemcpy(d_beads , h_beads , N_beads * sizeof(Bead), cudaMemcpyHostToDevice);
        

        int* d_cell_counts;
        int* d_bead_counts;
        int* d_cell_particle_indices;
        int* d_cell_bead_indices;
        // float* d_CX;
        // float* d_CY;
        cudaMalloc(&d_cell_counts , num_cells * sizeof(int));
        cudaMalloc(&d_bead_counts , num_cells * sizeof(int));
        cudaMalloc(&d_cell_particle_indices , num_cells * Max_particles_per_cell * sizeof(int));
        cudaMalloc(&d_cell_bead_indices , num_cells * Max_beads_per_cell * sizeof(int));
        // cudaMalloc(&d_CX , sizeof(float));
        // cudaMalloc(&d_CY , sizeof(float));

        // float* d_cell_momentum_x;
        // float* d_cell_momentum_y;
        // cudaMalloc(&d_cell_momentum_x , sizeof(float));
        // cudaMalloc(&d_cell_momentum_y , sizeof(float));

        float* d_logv;
        int* d_histogram;
        cudaMalloc(&d_logv , N * timesteps * sizeof(float));
        cudaMalloc(&d_histogram , bin * sizeof(int));

        //Main loop//   
        initial_velocities<<<blocks_for_particles, threads_per_block>>>(d_particles);
        initial_colloids_velocities<<<blocks_for_beads, threads_per_block>>>(d_beads);

        for (int t=0; t<timesteps; t++){
            // compute_colloid_COM<<<blocks_for_beads, threads_per_block>>>(d_beads, d_CX, d_CY);    
            dummyVELOCITY<<<blocks_for_beads, threads_per_block>>>(d_beads, dt);
            stream_colloids<<<blocks_for_beads, threads_per_block>>>(d_beads, d_particles, dt);
            // compute_colloid_COM<<<blocks_for_beads, threads_per_block>>>(d_beads, d_CX, d_CY);    
            // checkPOS<<<blocks_for_particles, threads_per_block>>>(d_particles, d_CX, d_CY);
            stream_particles<<<blocks_for_particles, threads_per_block>>>(d_particles, dt);
            // compute_colloid_COM<<<blocks_for_beads, threads_per_block>>>(d_beads, d_CX, d_CY);    
            // checkPOS<<<blocks_for_particles, threads_per_block>>>(d_particles, d_CX, d_CY);
            
            cudaMemset(d_cell_counts , 0 , num_cells * sizeof(int));   //Clearing cell's previous data//
            cudaMemset(d_bead_counts , 0, num_cells * sizeof(int));

            //Creating the random shift vector//
            float shiftx = cell_size * (((float)rand() / RAND_MAX) - 0.5f);
            float shifty = cell_size * (((float)rand() / RAND_MAX) - 0.5f);
            
            assign_particles<<<blocks_for_particles, threads_per_block>>>(d_particles, d_cell_counts, d_cell_particle_indices, shiftx, shifty);
            assign_colloids<<<blocks_for_beads, threads_per_block>>>(d_beads, shiftx, shifty, d_bead_counts, d_cell_bead_indices);
            
            // Calculate momentum of a target cell (change target_cell as needed)
            // int target_cell =600;
            // calculate_cell_momentum<<<blocks_for_cells, threads_per_block>>>(d_particles, d_beads, d_cell_counts, d_bead_counts, d_cell_particle_indices, d_cell_bead_indices, d_cell_momentum_x, d_cell_momentum_y, target_cell);
            // cudaMemcpy(h_cell_momentum_x, d_cell_momentum_x, sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(h_cell_momentum_y, d_cell_momentum_y, sizeof(float), cudaMemcpyDeviceToHost);
            
            // // Accumulate x-component for averaging
            // float momx = *h_cell_momentum_x;
            // h_mom_x_sum[t] += momx;
            
            logfile<<<blocks_for_particles, threads_per_block>>>(d_particles, d_logv, t);
            cudaMemset(d_histogram, 0, bin * sizeof(int));
            log_bin<<<blocks_for_particles, threads_per_block>>>(d_particles, d_logv, d_histogram, t, bin);
            cudaMemcpy(h_histogram , d_histogram, bin * sizeof(int), cudaMemcpyDeviceToHost);
            
            ofstream HISTOGRAM("histogram_" + to_string(t) + ".csv");
            HISTOGRAM << "v," << "fraction\n";
            for (int b = 0; b<bin; b++){
                float speed = bin_size * static_cast<float>(b);
                HISTOGRAM << speed << ", " << (h_histogram[b]) << "\n";
            }
            HISTOGRAM.close();

            // calc_COM(d_colloids);
            generate_random_velocities_particles<<<blocks_for_particles, threads_per_block>>>(d_particles);
            generate_random_velocities_beads<<<blocks_for_beads, threads_per_block>>>(d_beads);
            collide_particles<<<blocks_for_cells, threads_per_block>>>(d_particles, d_beads, d_cell_counts, d_bead_counts, d_cell_particle_indices, d_cell_bead_indices);
            collide_beads<<<blocks_for_beads, threads_per_block>>>(d_beads, dt);  
            
            // cudaMemcpy(h_CX , d_CX , sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(h_CY , d_CY , sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(h_beads, d_beads, N_beads * sizeof(Bead), cudaMemcpyDeviceToHost); // Copy bead positions for output

            // h_MSD[t] = (h_CX[0] - (Lx/2))*(h_CX[0] - (Lx/2)) + (h_CY[0] - (Ly/2))*(h_CY[0] - (Ly/2));
            cudaDeviceSynchronize();        

            // --- LAMMPS dump output for OVITO (only for first run) ---
            // if (run == 0) {
                lmp_traj << "ITEM: TIMESTEP\n";
                lmp_traj << t << "\n";
                lmp_traj << "ITEM: NUMBER OF ATOMS\n";
                lmp_traj << N_beads << "\n";
                lmp_traj << "ITEM: BOX BOUNDS pp pp pp\n";
                lmp_traj << 0 << " " << Lx << "\n";
                lmp_traj << 0 << " " << Ly << "\n";
                lmp_traj << 0 << " 1\n";
                lmp_traj << "ITEM: ATOMS id type x y z\n";
                for (int j = 0; j < N_beads; j++) {
                    lmp_traj << (j+1) << " 1 " << h_beads[j].X << " " << h_beads[j].Y << " 0\n";
                }
                // lmp_traj << (N_beads+1) << " 2 " << h_CX[0] << " " << h_CY[0] << " 0\n";
            // }
            // --- end LAMMPS dump output ---
            
            // Log momentum data (only for first run to avoid duplicate data)
            // if (run == 0) {
            //     momentum_log << t << "\t" << t*dt << "\t" << *h_cell_momentum_x << "\t" << *h_cell_momentum_y << "\n";
            // }
        }
            
        // Store this run's MSD in the all-runs array//
        // for (int t = 0; t < timesteps; t++) {
        //     h_MSD_all[run * timesteps + t] = h_MSD[t];
        // }

        // Free CUDA memory for this run
        cudaFree(d_particles);
        cudaFree(d_beads);
        cudaFree(d_cell_counts);
        cudaFree(d_bead_counts);
        cudaFree(d_cell_particle_indices);
        cudaFree(d_cell_bead_indices);
        // cudaFree(d_CX);
        // cudaFree(d_CY);
        // cudaFree(d_cell_momentum_x);
        // cudaFree(d_cell_momentum_y);
        cudaFree(d_logv);
        cudaFree(d_histogram);
    // }
    
    // Compute averages over runs and write to file
    // ofstream momentum_avg("cell_momentum_avg.txt");
    // momentum_avg << "timestep\ttime\tavg_momentum_x\n";
    // for (int t = 0; t < timesteps; t++) {
    //     float avg_x = h_mom_x_sum[t] / static_cast<float>(N_runs);
    //     momentum_avg << t << "\t" << t * dt << "\t" << avg_x << "\n";
    // }
    // momentum_avg.close();
    
    // // Close momentum log file
    // momentum_log.close();

    // Now average over runs and write to file
    // ofstream MSD_avg("log_MSD_avg.txt");
    // MSD_avg << "t" << "   " << "MSD_avg\n";
    // for (int t = 0; t < timesteps; t++) {
    //     float sum = 0.0f;
    //     for (int run = 0; run < N_runs; run++) {
    //         sum += h_MSD_all[run * timesteps + t];
    //     }
    //     float avg = sum / N_runs;
    //     MSD_avg << t*dt << " : " << avg << "\n";
    // }
    // MSD_avg.close();

    // Optionally, keep the original log_v.txt and log_MSD.txt for the last run only
    //Creating .txt file//
    // ofstream outfile("log_v.txt");
    // for (int t=0; t<timesteps; t++){
    //     outfile << t * dt << " : ";
    //     for (int a = 0; a<N; a++){
    //         outfile << h_logv[t * N + a] << ", ";  
    //     }    
    //     outfile << "\n";
    // }
    // outfile.close();

    // Write the last run's MSD data to log_MSD.txt for comparison
    // ofstream MSD("log_MSD.txt");
    // MSD << "t" << "   " << "MSD\n";
    // for (int t=0; t<timesteps; t++){
    //     MSD << t*dt << " : " << h_MSD_all[(N_runs-1) * timesteps + t];
    //     MSD << "\n"; 
    // }
    // MSD.close();

    lmp_traj.close(); // Close the LAMMPS trajectory file

    // Cleanup host memory
    delete[] h_particles;
    delete[] h_beads;
    delete[] h_logv;
    delete[] h_histogram;
    // delete h_CX;
    // delete h_CY;
    // delete[] h_MSD;
    // delete[] h_MSD_all;
    // delete h_cell_momentum_x;
    // delete h_cell_momentum_y;
    // delete[] h_mom_x_sum;

    return 0;
}
