#include <GL/glut.h>
#include <GL/gl.h>
#include <GL/glu.h>
#include <cuda_gl_interop.h>  
#include <iostream>
#include <cuda_runtime.h>
#include <cstdio>
#include <curand_kernel.h>

const int N = 2000;
const float Lx = 100.0f;
const float Ly = 100.0f;
const float v_max = 700.0f;
const int gridx = 100;
const int gridy = 100;
const int cell_size = 10;
const float dt= 0.001f;
const int threads_per_block = 256;
const float blocks = (N + threads_per_block - 1) / threads_per_block;
const int num_cells = cell_size * cell_size;
const int Max_particles_per_cell = 25;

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

    if (offset > Max_particles_per_cell) return;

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



GLuint vbo; // handle for the vertex buffer
void createVBO(GLuint* vbo, int num_particles) {
    glGenBuffers(1, vbo);                      
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);       
    glBufferData(GL_ARRAY_BUFFER,              
                 num_particles * 2 * sizeof(float),
                 NULL,                         
                 GL_DYNAMIC_DRAW);             
    glBindBuffer(GL_ARRAY_BUFFER, 0);          
}


cudaGraphicsResource* cuda_vbo_resource;
void registerVBOwithCUDA(GLuint vbo){
    cudaGraphicsGLRegisterBuffer(&cuda_vbo_resource,
                                  vbo,
                                  cudaGraphicsMapFlagsWriteDiscard);
}


__global__ void copy_positions_to_vbo(float* vbo_ptr, Particle* particles, int num_particles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_particles) return;

    vbo_ptr[2*i]     = particles[i].x;
    vbo_ptr[2*i + 1] = particles[i].y;
}


void updateVBOwithCUDA(Particle* particles) {
    float* dptr;
    
    // 1. Map the resource (gives CUDA access to it)
    cudaGraphicsMapResources(1, &cuda_vbo_resource, 0);

    // 2. Get a device pointer to the mapped buffer
    size_t num_bytes;
    cudaGraphicsResourceGetMappedPointer((void**)&dptr, &num_bytes, cuda_vbo_resource);

    // 3. Launch CUDA kernel to copy positions into this buffer
    // Each particle has an x and y coordinate, so 2 floats
    copy_positions_to_vbo<<<blocks, threads_per_block>>>(dptr, particles, N);

    // 4. Unmap the resource so OpenGL can use it again
    cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0);
}


void renderParticles(int num_particles) {
    glClear(GL_COLOR_BUFFER_BIT);               // Clear the screen

    glBindBuffer(GL_ARRAY_BUFFER, vbo);         // Bind our VBO
    glEnableClientState(GL_VERTEX_ARRAY);       // Enable vertex array usage
    glVertexPointer(2, GL_FLOAT, 0, 0);         // Interpret each vertex as 2 floats (x, y)

    glPointSize(3.0f);                          // Set size of each point (you can tweak this)
    glDrawArrays(GL_POINTS, 0, num_particles);  // Draw particles

    glDisableClientState(GL_VERTEX_ARRAY);      // Clean up
    glBindBuffer(GL_ARRAY_BUFFER, 0);           // Unbind the VBO
}


void display(){

    stream_particles<<<blocks, threads_per_block>>>(d_particles, N, dt, Lx, Ly);
    cudaDeviceSynchronize();

    cudaMemset(d_cell_counts , 0 , num_cells * sizeof(int));   //Clearing cell's previous data//

    assign_particles<<<blocks, threads_per_block>>>(d_particles, cell_size, d_cell_counts, d_cell_particle_indices, N, Max_particles_per_cell);
    cudaDeviceSynchronize();

    collide_particles<<<blocks, threads_per_block>>>(d_particles, d_cell_counts, d_cell_particle_indices, num_cells, Max_particles_per_cell);
    cudaDeviceSynchronize();

    updateVBOwithCUDA(d_particles);

    renderParticles(N);

    glutSwapBuffers(); 
}


void idle() {
    glutPostRedisplay();  // Marks the current window as needing a redisplay
}



int main(int argc, char** argv){

    //Initialising GLUT and setting up context//
    glutInit(&argc, argv);                      // Initialize GLUT system
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA); // Double-buffered + Color
    glutInitWindowSize(800, 600);               // Initial window size
    glutCreateWindow("MPCD Fluid Simulation");  // Creates OpenGL context + window

    glClearColor(0.0, 0.0, 0.0, 1.0);

    createVBO(&vbo, N);

    registerVBOwithCUDA(vbo);


    //Creating a pointer to Particle and N sized array//
    Particle* h_particles = new Particle[N];
    

    //Initialising random postitions and velocities//
    for (int i = 0; i<N; i++){
        h_particles[i].x = static_cast<float>(rand()) / RAND_MAX * Lx;
        h_particles[i].y = static_cast<float>(rand()) / RAND_MAX * Ly;
        h_particles[i].vx = static_cast<float>(rand()) / RAND_MAX - v_max;
        h_particles[i].vy = static_cast<float>(rand()) / RAND_MAX - v_max;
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


    //Set GLUT callbacks for rendering
    glutDisplayFunc(display);                     // Drawing logic
    glutIdleFunc(idle);                           // Keeps refreshing display

    //Enter GLUT event loop
    glutMainLoop();

    return 0;

}
