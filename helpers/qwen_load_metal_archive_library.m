// Inspect/exported archive as compiled library, without any shader source.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
int main(int argc,const char **argv){@autoreleasepool{
    if(argc!=2)return 2;
    NSError *error=nil;NSMutableDictionary *r=[@{@"scope":@"Compiled archive direct library load probe, not model",@"wholeModelAdmitted":@NO} mutableCopy];
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();NSData *bytes=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
    dispatch_data_t data=dispatch_data_create(bytes.bytes,bytes.length,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> library=[device newLibraryWithData:data error:&error];r[@"phase"]=@"load-library";
    if(library){r[@"type"]=@(library.type);r[@"functions"]=library.functionNames;
        if(library.type==MTLLibraryTypeExecutable){
            id<MTLFunction> function=[library newFunctionWithName:@"qwen_archive_exp"];r[@"phase"]=@"load-function";
            if(function){id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:function error:&error];r[@"phase"]=@"create-pipeline";
                if(pipeline){float x[2]={0,1};id<MTLBuffer> input=[device newBufferWithBytes:x length:sizeof(x) options:MTLResourceStorageModeShared];id<MTLBuffer> output=[device newBufferWithLength:sizeof(x) options:MTLResourceStorageModeShared];
                    id<MTLCommandQueue> queue=[device newCommandQueue];id<MTLCommandBuffer> command=[queue commandBuffer];id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];[encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];[encoder dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];uint32_t *words=output.contents;r[@"outputWords"]=@[@(words[0]),@(words[1])];r[@"success"]=@(command.status==MTLCommandBufferStatusCompleted);r[@"phase"]=@"execute-pipeline";if(command.error)error=command.error;
                }
            }
        }
    }
    if(error)r[@"error"]=error.localizedDescription;NSData *json=[NSJSONSerialization dataWithJSONObject:r options:NSJSONWritingPrettyPrinted error:nil];fwrite(json.bytes,1,json.length,stdout);fputc('\n',stdout);return [r[@"success"] boolValue]?0:1;
}}
