// Build-time compilation of every scalar entry in one fixed-context closure.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
int main(int argc,const char **argv){@autoreleasepool{
 if(argc!=4)return 2;
 NSData *manifest=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[3]]];
 NSDictionary *definition=manifest?[NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil]:nil;
 NSArray *entries=definition[@"entries"];
 NSError *error=nil;NSString *phase=@"availability";BOOL success=NO;
 NSMutableDictionary *report=[@{@"nativeLibraryCompiled":@NO,@"wholeModelParity":@NO,@"fastMathEnabled":@NO,@"compiledEntryCount":@0,@"threadsPerThreadgroup":@32,@"simdWidth":@32} mutableCopy];
 if(![entries isKindOfClass:[NSArray class]]||entries.count==0)return 2;
 if(@available(macOS 26.0,*)){
  id<MTLDevice> device=MTLCreateSystemDefaultDevice();if(!device)goto finish;
  NSString *source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&error];if(!source)goto finish;
  MTLCompileOptions *options=[MTLCompileOptions new];options.fastMathEnabled=NO;
  phase=@"compile-complete-closure";id<MTLLibrary> library=[device newLibraryWithSource:source options:options error:&error];if(!library)goto finish;
  NSSet *names=[NSSet setWithArray:library.functionNames];
  if(names.count!=entries.count){report[@"error"]=@"Compiled entry count does not match complete vocabulary";goto finish;}
  MTL4PipelineDataSetSerializerDescriptor *capture=[MTL4PipelineDataSetSerializerDescriptor new];capture.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
  id<MTL4PipelineDataSetSerializer> serializer=[device newPipelineDataSetSerializerWithDescriptor:capture];
  MTL4CompilerDescriptor *compilerDesc=[MTL4CompilerDescriptor new];compilerDesc.pipelineDataSetSerializer=serializer;
  id<MTL4Compiler> compiler=[device newCompilerWithDescriptor:compilerDesc error:&error];if(!compiler)goto finish;
  phase=@"compile-every-entry";
  for(NSUInteger index=0;index<entries.count;index++){@autoreleasepool{
   NSString *name=entries[index][@"name"];NSUInteger threads=[entries[index][@"threadsPerThreadgroup"] unsignedIntegerValue];
   if(![name isKindOfClass:[NSString class]]||threads<32||threads>1024||threads%32!=0)goto finish;
   if(![names containsObject:name]){report[@"error"]=@"Missing specialized scalar entry";goto finish;}
   MTL4LibraryFunctionDescriptor *function=[MTL4LibraryFunctionDescriptor new];function.name=name;function.library=library;
   MTL4ComputePipelineDescriptor *descriptor=[MTL4ComputePipelineDescriptor new];descriptor.computeFunctionDescriptor=function;descriptor.label=name;
   id<MTLComputePipelineState> pipeline=[compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];if(!pipeline)goto finish;
   if(pipeline.threadExecutionWidth!=32||pipeline.maxTotalThreadsPerThreadgroup<threads){report[@"error"]=@"Specialized MMA requires complete SIMD32 pipeline";goto finish;}
   report[@"compiledEntryCount"]=@(index+1);report[@"threadsPerThreadgroup"]=@(threads);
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
