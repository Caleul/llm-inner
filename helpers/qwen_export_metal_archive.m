// Build-time Metal4 pipeline export followed by archive-only execution probe.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define PHASE(value) do{phase=value;fprintf(stderr,"phase=%s\n",phase.UTF8String);fflush(stderr);}while(0)
int main(int argc,const char **argv){@autoreleasepool{
    if(argc!=2)return 2;
    NSMutableDictionary *report=[@{@"scope":@"Metal4 named pipeline archive proof; not model",@"wholeModelAdmitted":@NO} mutableCopy];
    NSError *error=nil;NSString *phase=@"availability";
    if(@available(macOS 26.0,*)){
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;
        NSString *source=@"#include <metal_stdlib>\nusing namespace metal;\nkernel void qwen_archive_exp(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],uint i [[thread_position_in_grid]]){y[i]=metal::precise::exp(x[i]);}";
        PHASE(@"build-library");id<MTLLibrary> library=[device newLibraryWithSource:source options:opts error:&error];
        if(!library)goto finish;
        MTL4PipelineDataSetSerializerDescriptor *capture=[MTL4PipelineDataSetSerializerDescriptor new];capture.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer=[device newPipelineDataSetSerializerWithDescriptor:capture];
        MTL4CompilerDescriptor *compilerDesc=[MTL4CompilerDescriptor new];compilerDesc.pipelineDataSetSerializer=serializer;
        PHASE(@"build-compiler");id<MTL4Compiler> compiler=[device newCompilerWithDescriptor:compilerDesc error:&error];if(!compiler)goto finish;
        MTL4LibraryFunctionDescriptor *function=[MTL4LibraryFunctionDescriptor new];function.name=@"qwen_archive_exp";function.library=library;
        MTL4ComputePipelineDescriptor *descriptor=[MTL4ComputePipelineDescriptor new];descriptor.computeFunctionDescriptor=function;descriptor.label=@"qwen.exp";
        PHASE(@"build-pipeline");id<MTLComputePipelineState> pipeline=[compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];if(!pipeline)goto finish;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        PHASE(@"serialize-archive");if(![serializer serializeAsArchiveAndFlushToURL:url error:&error])goto finish;
        report[@"serializedBytes"]=@([[NSData dataWithContentsOfURL:url] length]);
        // Archive lookup uses only the fixed pipeline label. No MTLLibrary,
        // function descriptor or shader source is provided to this lookup.
        pipeline=nil;function=nil;descriptor=nil;compiler=nil;compilerDesc=nil;serializer=nil;library=nil;source=nil;
        PHASE(@"load-archive");id<MTL4Archive> archive=[device newArchiveWithURL:url error:&error];if(!archive)goto finish;
        MTL4ComputePipelineDescriptor *lookup=[MTL4ComputePipelineDescriptor new];lookup.label=@"qwen.exp";MTL4LibraryFunctionDescriptor *lookupFunction=[MTL4LibraryFunctionDescriptor new];lookupFunction.name=@"qwen_archive_exp";lookup.computeFunctionDescriptor=lookupFunction;
        PHASE(@"load-named-pipeline");pipeline=[archive newComputePipelineStateWithDescriptor:lookup error:&error];if(!pipeline)goto finish;
        PHASE(@"execute-archive-pipeline");float x[2]={0,1};
        id<MTLBuffer> input=[device newBufferWithBytes:x length:sizeof(x) options:MTLResourceStorageModeShared];
        id<MTLBuffer> output=[device newBufferWithLength:sizeof(x) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue=[device newCommandQueue];id<MTLCommandBuffer> command=[queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];[encoder endEncoding];[command commit];NSDate *deadline=[NSDate dateWithTimeIntervalSinceNow:10];while(command.status<MTLCommandBufferStatusCompleted&&deadline.timeIntervalSinceNow>0){[NSThread sleepForTimeInterval:.01];}
        uint32_t *words=output.contents;report[@"outputWords"]=@[@(words[0]),@(words[1])];report[@"commandStatus"]=@(command.status);report[@"success"]=@(command.status==MTLCommandBufferStatusCompleted);
        if(command.error)error=command.error;
    }
finish:
    report[@"phase"]=phase;if(error)report[@"error"]=error.localizedDescription;
    NSData *json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];fwrite(json.bytes,1,json.length,stdout);fputc('\n',stdout);return [report[@"success"] boolValue]?0:1;
}}
