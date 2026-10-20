// Build-time Metal serialization probe; never a final model executor.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
int main(int argc,const char **argv){@autoreleasepool{
    if(argc<2||argc>3)return 2;
    NSMutableDictionary *report=[@{@"scope":@"Build-time compiled Metal export/load probe, not whole model",@"wholeModelAdmitted":@NO} mutableCopy];
    NSError *error=nil;
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    NSString *source=@"#include <metal_stdlib>\nusing namespace metal;\nkernel void qwen_export_exp(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],uint i [[thread_position_in_grid]]){y[i]=metal::precise::exp(x[i]);}";
    MTLCompileOptions *options=[MTLCompileOptions new];options.fastMathEnabled=NO;
    options.libraryType=argc==3?MTLLibraryTypeExecutable:MTLLibraryTypeDynamic;options.installName=@"qwen-compiled-probe";
    id<MTLLibrary> library=[device newLibraryWithSource:source options:options error:&error];
    NSString *phase=@"compile-dynamic-library";
    id<MTLDynamicLibrary> dynamic=nil;
    NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
    if(library){phase=@"create-device-dynamic-library";dynamic=[device newDynamicLibrary:library error:&error];}
    if(dynamic){phase=@"serialize-device-library";if([dynamic serializeToURL:url error:&error]){
        NSData *bytes=[NSData dataWithContentsOfURL:url];report[@"serializedBytes"]=@(bytes.length);
        dispatch_data_t encoded=dispatch_data_create(bytes.bytes,bytes.length,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        phase=@"load-serialized-bytes";id<MTLLibrary> loaded=[device newLibraryWithData:encoded error:&error];
        if(loaded){report[@"loadedFunctions"]=loaded.functionNames;report[@"loadedLibraryType"]=@(loaded.type);phase=@"create-loaded-kernel";
            if(loaded.type!=MTLLibraryTypeExecutable){report[@"error"]=@"Serialized dynamic library is not an executable kernel library";goto finish;}
            id<MTLFunction> function=[loaded newFunctionWithName:@"qwen_export_exp"];
            if(function){id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:function error:&error];
                if(pipeline){phase=@"execute-loaded-kernel";float x[2]={0,1};
                    id<MTLBuffer> input=[device newBufferWithBytes:x length:sizeof(x) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> output=[device newBufferWithLength:sizeof(x) options:MTLResourceStorageModeShared];
                    id<MTLCommandQueue> queue=[device newCommandQueue];id<MTLCommandBuffer> command=[queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];
                    [encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];
                    [encoder dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
                    [encoder endEncoding];[command commit];[command waitUntilCompleted];
                    uint32_t *words=output.contents;report[@"outputWords"]=@[@(words[0]),@(words[1])];
                    report[@"commandStatus"]=@(command.status);report[@"success"]=@(command.status==MTLCommandBufferStatusCompleted);
                    if(command.error)error=command.error;
                }
            }
        }
    }}
finish:
    report[@"phase"]=phase;if(error)report[@"error"]=error.localizedDescription;
    NSData *json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];
    fwrite(json.bytes,1,json.length,stdout);fputc('\n',stdout);return [report[@"success"] boolValue]?0:1;
}}
