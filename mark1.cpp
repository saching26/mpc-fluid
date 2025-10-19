#include<GL/glew.h>
#include<GLFW/glfw3.h>
#include <iostream>
#include <random>
#include <vector>
#include <cmath>
#include <thread>
#include <chrono>

using namespace std;

const int N = 2000;
const float Lx = 100.0f;
const float Ly = 100.0f;
const float v_max = 700.0f;
const int gridx = 100;
const int gridy = 100;
const int cell_size = 10;
const float dt = 0.001f;
const int num_cells = cell_size * cell_size;

struct Particle{
    float x,y;
    float vx,vy;
};


vector<Particle> particles(N);
vector<vector<int>> cells(cell_size * cell_size);


//Random number generator in the specified range//
float rand_float(float min, float max){
    static mt19937 rng(random_device{}());
    uniform_real_distribution<float> dist(min,max);
    return dist(rng);
}


/*To choose the orientation of rotation*/
int randomSign() {
    static random_device rd;
    static mt19937 gen(rd());  // Mersenne Twister engine
    static uniform_int_distribution<int> dist(0, 1);

    return dist(gen) == 0 ? -1 : 1;
}


/*To stream particles*/
void stream_particles(vector<Particle> &particles, float dt){

    for (int i = 0; i < N; i++)
    {   particles[i].x += (particles[i].vx) *dt;   
        particles[i].y += (particles[i].vy) *dt;  
        
        if (particles[i].x < 0) particles[i].x += Lx;
        if (particles[i].x >= Lx) particles[i].x -= Lx;
        if (particles[i].y < 0) particles[i].y += Ly;
        if (particles[i].y >= Ly) particles[i].y -= Ly;
    }
}


/*To assign particles to cells*/
void assign_particles_to_cells(vector<Particle> &particles, vector<vector<int>> &cells){

    // Clear previous assignments//
    for (auto& cell : cells) {
        cell.clear();
    }

    //To assign a particle in a cell//
    for (int i = 0; i < N; i++){
        int cellx = (particles[i].x)/cell_size;
        int celly = (particles[i].y)/cell_size;
        
        if (cellx >= 0 && cellx < gridx && celly >= 0 && celly < gridy){
            int cell_index = celly * cell_size + cellx;
            cells[cell_index].push_back(i);
        }
  
    }

    // /*To print which particles in which cell*/
    // for (int i = 0; i < cells.size(); ++i) {
    // // if (!cells[i].empty()) {
    //     std::cout << "Cell " << i << " has particles: ";
    //     for (int idx : cells[i]) {
    //         std::cout << idx << " ";
    //     }
    //     std::cout << "\n";
    // }
    // // }   
}


/*To collide particles*/
void collide_particles(vector<Particle> &particles, vector<vector<int>> &cells, float Rotation_Angle = M_PI / 2){
    for (const auto& cell : cells){
        if (cell.size() == 0) continue;

        // Compute center-of-mass velocity // 
        float vx_cm = 0.0f, vy_cm = 0.0f;
        for (int i: cell){
            vx_cm += particles[i].vx;
            vy_cm += particles[i].vy;
        }
        vx_cm /= cell.size();
        vy_cm /= cell.size();

        /*Relative velocity and rotation of velocity*/
        float theta = randomSign() * Rotation_Angle;
        float cos_theta = cos(theta);    
        float sin_theta = sin(theta);   

        for (int i: cell){
            float rel_vx = particles[i].vx - vx_cm;
            float rel_vy = particles[i].vy - vy_cm;
            float rot_vx = rel_vx*cos_theta - rel_vy*sin_theta;
            float rot_vy= rel_vx*sin_theta + rel_vy*cos_theta;
            
            particles[i].vx = vx_cm + rot_vx;
            particles[i].vy = vy_cm + rot_vy;
        }

    }

}


float toGL(float coord, float domain_size){
        return 2.0f * (coord / domain_size) - 1.0f;
    }




int main(){

        //To create random postion and velocities for all particles//
    for (int i = 0; i < N; i++){
        particles[i].x = rand_float(0.0f, Lx);
        particles[i].y = rand_float(0.0f, Ly);
        particles[i].vx = rand_float(-v_max, v_max);
        particles[i].vy = rand_float(-v_max, v_max);
    }
    
    // /*Printing some particles for sanity check*/
    // for (int i = 0; i < N; i++){
    //     cout << "Particle " << i << ": "
    //     << "Pos(" << particles[i].x << ", " << particles[i].y << "), "
    //     << "Vel(" << particles[i].vx << ", " << particles[i].vy << ")\n";      
    //  }
    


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
    glPointSize(2.5f);
    glEnable(GL_PROGRAM_POINT_SIZE);


    /*Main loop for drawing and writing visualising actions*/
    while (!glfwWindowShouldClose(window)) {

        /*Main loop of the simulation*/
        stream_particles(particles, dt);
        assign_particles_to_cells(particles, cells);
        collide_particles(particles, cells, M_PI / 2);


        /*Drawing particles and setting the background*/
        glClearColor(0.1f, 0.1f, 0.2f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glBegin(GL_POINTS);
        

        /*Normalizing OpenGL coordinates in [-1, 1]*/
        for (const auto &p : particles){
            glColor3f(1.0f, 0.5f, 0.2f);
            glVertex2f(toGL(p.x, Lx), toGL(p.y, Ly));
        }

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
