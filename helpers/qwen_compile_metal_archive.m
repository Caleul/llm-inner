// Build-time shader compiler/exporter. No shader compilation at inference.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(int argc,const char **argv){@autoreleasepool{
    if(argc!=5)return 2;
    NSError *error=nil;NSString *phase=@"availability";BOOL success=NO;
    NSMutableDictionary *report=[@{@"scope":@"Compiled mathematical kernel archive, not complete model",@"wholeModelAdmitted":@NO,@"fastMathEnabled":@NO} mutableCopy];
    if(@available(macOS 26.0,*)){
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        NSString *text=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&error];
        if(!text)goto finish;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;
        phase=@"compile-library";id<MTLLibrary> library=[device newLibraryWithSource:text options:opts error:&error];if(!library)goto finish;
        MTL4PipelineDataSetSerializerDescriptor *capture=[MTL4PipelineDataSetSerializerDescriptor new];capture.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer=[device newPipelineDataSetSerializerWithDescriptor:capture];
        MTL4CompilerDescriptor *compilerDesc=[MTL4CompilerDescriptor new];compilerDesc.pipelineDataSetSerializer=serializer;
        phase=@"create-compiler";id<MTL4Compiler> compiler=[device newCompilerWithDescriptor:compilerDesc error:&error];if(!compiler)goto finish;
        MTL4LibraryFunctionDescriptor *function=[MTL4LibraryFunctionDescriptor new];function.name=[NSString stringWithUTF8String:argv[3]];function.library=library;
        MTL4ComputePipelineDescriptor *descriptor=[MTL4ComputePipelineDescriptor new];descriptor.computeFunctionDescriptor=function;descriptor.label=[NSString stringWithUTF8String:argv[4]];
        phase=@"compile-pipeline";id<MTLComputePipelineState> pipeline=[compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];if(!pipeline)goto finish;
        phase=@"serialize-archive";NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];success=[serializer serializeAsArchiveAndFlushToURL:url error:&error];
        if(success){report[@"archiveBytes"]=@([[NSData dataWithContentsOfURL:url] length]);report[@"function"]=function.name;report[@"label"]=descriptor.label;report[@"device"]=device.name;}
    }
finish:
    report[@"phase"]=phase;report[@"success"]=@(success);if(error)report[@"error"]=error.localizedDescription;
    NSData *json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];fwrite(json.bytes,1,json.length,stdout);fputc('\n',stdout);return success?0:1;
}}
