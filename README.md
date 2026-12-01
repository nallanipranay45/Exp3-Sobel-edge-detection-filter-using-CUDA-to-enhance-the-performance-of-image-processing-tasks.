# Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks.
<h3>ENTER YOUR NAME</h3>LAKSHMI PRANAY N
<h3>ENTER YOUR REGISTER NO</h3>212225240077
<h3>EX. NO</h3>03
<h3>DATE</h3>23-11-2026
<h1> <align=center> Sobel edge detection filter using CUDA </h3>
  Implement Sobel edge detection filtern using GPU.</h3>
Experiment Details:
  
## AIM:
  The Sobel operator is a popular edge detection method that computes the gradient of the image intensity at each pixel. It uses convolution with two kernels to determine the gradient in both the x and y directions. This lab focuses on utilizing CUDA to parallelize the Sobel filter implementation for efficient processing of images.

Code Overview: You will work with the provided CUDA implementation of the Sobel edge detection filter. The code reads an input image, applies the Sobel filter in parallel on the GPU, and writes the result to an output image.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
CUDA Toolkit and OpenCV installed.
A sample image for testing.

## PROCEDURE:
Tasks: 
a. Modify the Kernel:

Update the kernel to handle color images by converting them to grayscale before applying the Sobel filter.
Implement boundary checks to avoid reading out of bounds for pixels on the image edges.

b. Performance Analysis:

Measure the performance (execution time) of the Sobel filter with different image sizes (e.g., 256x256, 512x512, 1024x1024).
Analyze how the block size (e.g., 8x8, 16x16, 32x32) affects the execution time and output quality.

c. Comparison:

Compare the output of your CUDA Sobel filter with a CPU-based Sobel filter implemented using OpenCV.
Discuss the differences in execution time and output quality.

## PROGRAM:
```

%%writefile sobelEdgeDetectionFilter.cu
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

__global__ void sobelFilter(unsigned char *srcImage,
                            unsigned char *dstImage,
                            unsigned int width,
                            unsigned int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int Kx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    int Ky[3][3] = {
        { 1,  2,  1},
        { 0,  0,  0},
        {-1, -2, -1}
    };

    // Check image boundaries
    if (x < width && y < height) {

        // Set border pixels to zero
        if (x == 0 || y == 0 || x >= width - 1 || y >= height - 1) {
            dstImage[y * width + x] = 0;
            return;
        }

        float Gx = 0.0f;
        float Gy = 0.0f;

        // Apply 3x3 Sobel kernels
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {

                float pixel = srcImage[(y + ky) * width + (x + kx)];

                Gx += pixel * Kx[ky + 1][kx + 1];
                Gy += pixel * Ky[ky + 1][kx + 1];
            }
        }

        // Calculate edge magnitude (approximation)
        float magnitude = fabsf(Gx) + fabsf(Gy);

        // Clamp result between 0 and 255
        if (magnitude > 255.0f)
            magnitude = 255.0f;

        dstImage[y * width + x] = (unsigned char)magnitude;
    }
}

void checkCudaErrors(cudaError_t r) {
    if (r != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(r));
        exit(EXIT_FAILURE);
    }
}

int main() {

    // Read input image
    cv::Mat image = cv::imread("/content/images.jpg", cv::IMREAD_COLOR);

    if (image.empty()) {
        printf("Error: Image not found.\n");
        return -1;
    }

    // Convert color image to grayscale
    cv::Mat grayImage;
    cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);

    int width = grayImage.cols;
    int height = grayImage.rows;

    size_t imageSize = width * height * sizeof(unsigned char);

    // Allocate host memory for output
    unsigned char *h_outputImage =
        (unsigned char *)malloc(imageSize);

    if (h_outputImage == nullptr) {
        fprintf(stderr, "Failed to allocate host memory\n");
        return -1;
    }

    // Allocate device memory
    unsigned char *d_inputImage, *d_outputImage;

    checkCudaErrors(cudaMalloc((void**)&d_inputImage, imageSize));
    checkCudaErrors(cudaMalloc((void**)&d_outputImage, imageSize));

    // Copy grayscale input image to GPU
    checkCudaErrors(cudaMemcpy(
        d_inputImage,
        grayImage.data,
        imageSize,
        cudaMemcpyHostToDevice));

    // CUDA events for timing
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    // Configure CUDA threads and blocks
    dim3 blockSize(16, 16);
    dim3 gridSize(
        (width + blockSize.x - 1) / blockSize.x,
        (height + blockSize.y - 1) / blockSize.y
    );

    // Launch CUDA kernel
    checkCudaErrors(cudaEventRecord(start));

    sobelFilter<<<gridSize, blockSize>>>(
        d_inputImage, d_outputImage, width, height);

    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

    // Calculate execution time
    float milliseconds = 0.0f;
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    // Copy output from GPU to CPU
    checkCudaErrors(cudaMemcpy(
        h_outputImage,
        d_outputImage,
        imageSize,
        cudaMemcpyDeviceToHost));

    // Create and save output image
    cv::Mat outputImage(height, width, CV_8UC1, h_outputImage);

    if (!cv::imwrite("output_sobel.jpeg", outputImage)) {
        printf("Error: Failed to save output image.\n");
    } else {
        printf("Sobel edge image saved successfully.\n");
    }

    // Free memory
    free(h_outputImage);
    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Print execution time
    printf("Total time taken: %f milliseconds\n", milliseconds);

    return 0;
}
```
## OUTPUT:
original image:
<img width="632" height="415" alt="image" src="https://github.com/user-attachments/assets/f87f9ec5-9ae6-4fe7-8a2f-e9d079653fa8" />

edge detected image:
<img width="632" height="412" alt="image" src="https://github.com/user-attachments/assets/78f85c69-789d-4787-890e-126fcaf3dcdc" />

## RESULT:
Thus the program has been executed by using CUDA to  0.132256 milliseconds..

Questions:

What challenges did you face while implementing the Sobel filter for color images?
Answer:
     Handling color channels, grayscale conversion, pixel boundaries, and CUDA memory management.
How did changing the block size influence the performance of your CUDA implementation?
Answer:
     Changing block size affected GPU performance; 16×16 provided a good balance between parallelism and overhead.
What were the differences in output between the CUDA and CPU implementations? Discuss any discrepancies.
Answer:
     Both produced similar edge images, with minor differences due to rounding and pixel handling. CUDA was faster due to parallel processing.
Suggest potential optimizations for improving the performance of the Sobel filter.
Answer:
     Use shared memory, coalesced memory access, optimized block sizes, and reduce CPU–GPU data transfers.

Deliverables:

Modified CUDA code with comments explaining your changes.
A report summarizing your findings, including graphs of execution times and a comparison of outputs.
Answers to the questions posed in the experiment.
Tools Required:Google collab

