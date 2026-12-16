// `Texture*.SampleGrad` must lower on the CUDA/PTX targets to the `tex*Grad<T>`
// CUDA runtime built-ins, mirroring `SampleLevel`'s `tex*Lod<T>` lowering:
// explicit gradients instead of a level, the array layer as a separate `int`,
// and `float4` gradients for 3D and cube textures (Slang's `float3` gradients
// are reshaped up). Before the fix every use was rejected with E36107.
// Each entry point is compiled separately so the filecheck lines can pin the
// built-in emitted per texture shape.

//TEST:SIMPLE(filecheck=T1D): -target cuda -entry e1D -stage compute
//TEST:SIMPLE(filecheck=T2D): -target cuda -entry e2D -stage compute
//TEST:SIMPLE(filecheck=T2D3): -target cuda -entry e2DFloat3 -stage compute
//TEST:SIMPLE(filecheck=T3D): -target cuda -entry e3D -stage compute
//TEST:SIMPLE(filecheck=T1DA): -target cuda -entry e1DArray -stage compute
//TEST:SIMPLE(filecheck=T2DA): -target cuda -entry e2DArray -stage compute
//TEST:SIMPLE(filecheck=TCUBE): -target cuda -entry eCube -stage compute
//TEST:SIMPLE(filecheck=TCUBEA): -target cuda -entry eCubeArray -stage compute
//TEST:SIMPLE(filecheck=TCOMBINED): -target cuda -entry eCombined -stage compute

// PTX: the same lowering survives the NVRTC compile of the emitted CUDA.
//TEST:SIMPLE(filecheck=TPTX): -target ptx -entry e2D -stage compute

Texture1D<float4> t1D;
Texture2D<float4> t2D;
Texture2D<float3> t2DFloat3;
Texture3D<float4> t3D;
Texture1DArray<float4> t1DArray;
Texture2DArray<float4> t2DArray;
TextureCube<float4> tCube;
TextureCubeArray<float4> tCubeArray;

Sampler2D<float4> t2DCombined;

SamplerState samp;
RWStructuredBuffer<float4> output;

//T1D: tex1DGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void e1D() { output[0] = t1D.SampleGrad(samp, 0.5f, 0.01f, 0.01f); }

//T2D: tex2DGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void e2D()
{
    output[0] = t2D.SampleGrad(samp, float2(0.5f, 0.5f), float2(0.01f, 0.0f), float2(0.0f, 0.01f));
}

//T2D3: _slang_vector_reshape<float, 3, float, 4>(tex2DGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void e2DFloat3()
{
    output[0] = float4(t2DFloat3.SampleGrad(samp, float2(0.5f, 0.5f), float2(0.01f, 0.0f), float2(0.0f, 0.01f)), 0.0f);
}

//T3D: tex3DGrad<float4
//T3D: _slang_vector_reshape<float, 4, float, 3>(
[shader("compute")][numthreads(1, 1, 1)]
void e3D()
{
    output[0] = t3D.SampleGrad(samp, float3(0.5f, 0.5f, 0.5f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f));
}

//T1DA: tex1DLayeredGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void e1DArray()
{
    output[0] = t1DArray.SampleGrad(samp, float2(0.5f, 0.0f), 0.01f, 0.01f);
}

//T2DA: tex2DLayeredGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void e2DArray()
{
    output[0] = t2DArray.SampleGrad(samp, float3(0.5f, 0.5f, 0.0f), float2(0.01f, 0.0f), float2(0.0f, 0.01f));
}

//TCUBE: texCubemapGrad<float4
//TCUBE: _slang_vector_reshape<float, 4, float, 3>(
[shader("compute")][numthreads(1, 1, 1)]
void eCube()
{
    output[0] = tCube.SampleGrad(samp, float3(0.5f, 0.5f, 0.5f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f));
}

//TCUBEA: texCubemapLayeredGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void eCubeArray()
{
    output[0] = tCubeArray.SampleGrad(samp, float4(0.5f, 0.5f, 0.5f, 0.0f), float3(0.01f, 0.0f, 0.0f), float3(0.0f, 0.01f, 0.0f));
}

//TCOMBINED: tex2DGrad<float4
[shader("compute")][numthreads(1, 1, 1)]
void eCombined()
{
    output[0] = t2DCombined.SampleGrad(float2(0.5f, 0.5f), float2(0.01f, 0.0f), float2(0.0f, 0.01f));
}

//TPTX: tex.grad
