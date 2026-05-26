#include <stdio.h>
#include <cuda_fp16.h>
#include <vector_types.h>
#include <cuComplex.h>
#include <thrust/complex.h>

int main() {
    // Scalars
    printf("bool: sizeof=%zu, dict=%d\n", sizeof(bool), 1);
    printf("char: sizeof=%zu, dict=%d\n", sizeof(char), 1);
    printf("signed char: sizeof=%zu, dict=%d\n", sizeof(signed char), 1);
    printf("unsigned char: sizeof=%zu, dict=%d\n", sizeof(unsigned char), 1);
    printf("uchar: sizeof=%zu, dict=%d\n", sizeof(unsigned char), 1);

    printf("short: sizeof=%zu, dict=%d\n", sizeof(short), 2);
    printf("unsigned short: sizeof=%zu, dict=%d\n", sizeof(unsigned short), 2);
    printf("ushort: sizeof=%zu, dict=%d\n", sizeof(unsigned short), 2);

    printf("int: sizeof=%zu, dict=%d\n", sizeof(int), 4);
    printf("unsigned int: sizeof=%zu, dict=%d\n", sizeof(unsigned int), 4);
    printf("uint: sizeof=%zu, dict=%d\n", sizeof(unsigned int), 4);

    printf("long: sizeof=%zu, dict=%d\n", sizeof(long), 8);
    printf("unsigned long: sizeof=%zu, dict=%d\n", sizeof(unsigned long), 8);
    printf("ulong: sizeof=%zu, dict=%d\n", sizeof(unsigned long), 8);

    printf("long long: sizeof=%zu, dict=%d\n", sizeof(long long), 8);
    printf("unsigned long long: sizeof=%zu, dict=%d\n", sizeof(unsigned long long), 8);

    printf("float: sizeof=%zu, dict=%d\n", sizeof(float), 4);
    printf("double: sizeof=%zu, dict=%d\n", sizeof(double), 8);

    printf("half: sizeof=%zu, dict=%d\n", sizeof(__half), 2);
    printf("__half: sizeof=%zu, dict=%d\n", sizeof(__half), 2);
    printf("half2: sizeof=%zu, dict=%d\n", sizeof(__half2), 4);
    printf("__half2: sizeof=%zu, dict=%d\n", sizeof(__half2), 4);

    // Vectors
    printf("char2: sizeof=%zu, dict=%d\n", sizeof(char2), 2);
    printf("uchar2: sizeof=%zu, dict=%d\n", sizeof(uchar2), 2);
    printf("short2: sizeof=%zu, dict=%d\n", sizeof(short2), 4);
    printf("ushort2: sizeof=%zu, dict=%d\n", sizeof(ushort2), 4);
    printf("int2: sizeof=%zu, dict=%d\n", sizeof(int2), 8);
    printf("uint2: sizeof=%zu, dict=%d\n", sizeof(uint2), 8);
    printf("long2: sizeof=%zu, dict=%d\n", sizeof(long2), 16);
    printf("ulong2: sizeof=%zu, dict=%d\n", sizeof(ulong2), 16);
    printf("float2: sizeof=%zu, dict=%d\n", sizeof(float2), 8);
    printf("double2: sizeof=%zu, dict=%d\n", sizeof(double2), 16);

    printf("char4: sizeof=%zu, dict=%d\n", sizeof(char4), 4);
    printf("uchar4: sizeof=%zu, dict=%d\n", sizeof(uchar4), 4);
    printf("short4: sizeof=%zu, dict=%d\n", sizeof(short4), 8);
    printf("ushort4: sizeof=%zu, dict=%d\n", sizeof(ushort4), 8);
    printf("int4: sizeof=%zu, dict=%d\n", sizeof(int4), 16);
    printf("uint4: sizeof=%zu, dict=%d\n", sizeof(uint4), 16);
    printf("long4: sizeof=%zu, dict=%d\n", sizeof(long4), 32);
    printf("ulong4: sizeof=%zu, dict=%d\n", sizeof(ulong4), 32);
    printf("float4: sizeof=%zu, dict=%d\n", sizeof(float4), 16);
    printf("double4: sizeof=%zu, dict=%d\n", sizeof(double4), 32);

    // Complex
    printf("cuComplex: sizeof=%zu, dict=%d\n", sizeof(cuComplex), 8);
    printf("cuFloatComplex: sizeof=%zu, dict=%d\n", sizeof(cuFloatComplex), 8);
    printf("cuDoubleComplex: sizeof=%zu, dict=%d\n", sizeof(cuDoubleComplex), 16);
      typedef thrust::complex<float> cfloat;
    typedef thrust::complex<double> cdouble;

    printf("thrust::complex<float>: sizeof=%zu, dict=%d\n", sizeof(cfloat), 8);
    printf("thrust::complex<double>: sizeof=%zu, dict=%d\n", sizeof(cdouble), 16);



    return 0;
}
