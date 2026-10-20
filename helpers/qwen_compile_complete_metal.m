// Build-time compilation of every scalar entry in one fixed-context closure.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
int main(int argc,const char **argv){@autoreleasepool{
 if(argc!=5)return 2;
 NSUInteger n=strtoull(argv[3],NULL,10),vocab=strtoull(argv[4],NULL,10);
 NSError *error=nil;NSString *phase=@"availability";BOOL success=NO;
 NSMutableDictionary *report=[@{@"nativeLibraryCompiled":@NO,@"wholeModelParity":@NO,@"fastMathEnabled":@NO,@"fixedContext":@(n),@"compiledEntryCount":@0,@"threadsPerThreadgroup":@32,@"simdWidth":@32} mutableCopy];
 if(n<1||n>=262144||vocab<1)goto finish;
 if(@available(macOS 26.0,*)){
  id<MTLDevice> device=MTLCreateSystemDefaultDevice();if(!device)goto finish;
  NSString *source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&error];if(!source)goto finish;
  MTLCompileOptions *options=[MTLCompileOptions new];options.fastMathEnabled=NO;
  phase=@"compile-complete-closure";id<MTLLibrary> library=[device newLibraryWithSource:source options:options error:&error];if(!library)goto finish;
  NSSet *names=[NSSet setWithArray:library.functionNames];
  if(names.count!=vocab+1){report[@"error"]=@"Compiled entry count does not match complete vocabulary";goto finish;}
  MTL4PipelineDataSetSerializerDescriptor *capture=[MTL4PipelineDataSetSerializerDescriptor new];capture.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
  id<MTL4PipelineDataSetSerializer> serializer=[device newPipelineDataSetSerializerWithDescriptor:capture];
  MTL4CompilerDescriptor *compilerDesc=[MTL4CompilerDescriptor new];compilerDesc.pipelineDataSetSerializer=serializer;
  id<MTL4Compiler> compiler=[device newCompilerWithDescriptor:compilerDesc error:&error];if(!compiler)goto finish;
  phase=@"compile-every-entry";
  for(NSUInteger index=0;index<=vocab;index++){@autoreleasepool{
   NSString *name=index==0?[NSString stringWithFormat:@"qwen_N%lu_all",(unsigned long)n]:[NSString stringWithFormat:@"qwen_N%lu_logit_%lu",(unsigned long)n,(unsigned long)(index-1)];
   if(![names containsObject:name]){report[@"error"]=@"Missing specialized scalar entry";goto finish;}
   MTL4LibraryFunctionDescriptor *function=[MTL4LibraryFunctionDescriptor new];function.name=name;function.library=library;
   MTL4ComputePipelineDescriptor *descriptor=[MTL4ComputePipelineDescriptor new];descriptor.computeFunctionDescriptor=function;descriptor.label=name;
   id<MTLComputePipelineState> pipeline=[compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];if(!pipeline)goto finish;
   if(pipeline.threadExecutionWidth!=32||pipeline.maxTotalThreadsPerThreadgroup<32){report[@"error"]=@"Specialized MMA requires complete SIMD32 pipeline";goto finish;}
   report[@"compiledEntryCount"]=@(index+1);
  }}
  phase=@"serialize-compiled-entries";NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];if(![serializer serializeAsArchiveAndFlushToURL:url error:&error])goto finish;
  phase=@"read-back-compiled-library";NSData *bytes=[NSData dataWithContentsOfURL:url];
  dispatch_data_t data=dispatch_data_create(bytes.bytes,bytes.length,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  id<MTLLibrary> readback=[device newLibraryWithData:data error:&error];
  if(!readback||readback.type!=MTLLibraryTypeExecutable||![[NSSet setWithArray:readback.functionNames] isEqualToSet:names])goto finish;
  success=YES;report[@"nativeLibraryCompiled"]=@YES;report[@"compiledFunctionNamesReadBack"]=@YES;report[@"libraryBytes"]=@(bytes.length);report[@"device"]=device.name;
 }
finish:
 report[@"phase"]=phase;if(error)report[@"error"]=error.localizedDescription;
 NSData *json=[NSJSONSerialization dataWithJSONObject:report options:0 error:nil];fwrite(json.bytes,1,json.length,stdout);fputc('\n',stdout);return success?0:1;
}}
