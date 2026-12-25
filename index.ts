import { GoogleGenerativeAI } from "@google/generative-ai";
import type { AdapterOptions } from "./types.js";
import type { ImageGenerationAdapter } from "adminforth";
import { afLogger, checkIfLinkInAllowedHosts } from "adminforth";

export default class ImageGenerationAdapterNanoBanana implements ImageGenerationAdapter {
  options: AdapterOptions;
  private genAI: GoogleGenerativeAI;
  private static allowedHostsWarningShown = false;

  constructor(options: AdapterOptions) {
    this.options = options;
    this.options.model = options.model || 'gemini-nano-banana-2.1';
    this.genAI = new GoogleGenerativeAI(this.options.nanoBananaApiKey);
    if (!this.options.attachImagesAllowedHosts && !ImageGenerationAdapterNanoBanana.allowedHostsWarningShown) {
      ImageGenerationAdapterNanoBanana.allowedHostsWarningShown = true;
      afLogger.warn('Nano Banana Image generation adapter: No attachImagesAllowedHosts specified, images will be downloaded from any host. This may be a security risk.');
    }
  }
 
  validate(): void {
    if (!this.options.nanoBananaApiKey) {
      throw new Error("Nano Banana (Google) API Key is required");
    }
  }

  outputImagesMaxCountSupported(): number {
    return 4;
  }

  outputDimensionsSupported(): string[] {
    return ['1024x1024', '1440x1024', '1024x1440'];
  }

  inputFileExtensionSupported(): string[] {
    return ['png', 'jpg', 'jpeg'];
  }

  private async urlToGenerativePart(url: string) {
    checkIfLinkInAllowedHosts(url, this.options.attachImagesAllowedHosts);
    const response = await fetch(url, {    
      redirect: 'manual'
    });
    if (!response.ok) {
      throw new Error(`Failed to fetch image from URL: ${url}, status: ${response.status}`);
    }
    const buffer = await response.arrayBuffer();
    const contentType = response.headers.get("content-type") || "image/jpeg";
    return {
      inlineData: {
        data: Buffer.from(buffer).toString("base64"),
        mimeType: contentType,
      },
    };
  }

  private mapSizeToImageConfig(size: string) {
    const [width, height] = size.split('x').map(Number);

    const knownRatios: Record<string, string> = {
      '1:1': '1:1', '16:9': '16:9', '9:16': '9:16',
      '4:3': '4:3', '3:4': '3:4', '3:2': '3:2', '2:3': '2:3',
      '21:9': '21:9', '4:1': '4:1', '8:1': '8:1',
      '45:32': '4:3' // 1440x1024, Gemini has no closer ratio
    };
    const ratioKey = Object.keys(knownRatios).find(k => {
      const [rw, rh] = k.split(':').map(Number);
      return Math.abs(rw / rh - width / height) < 0.05; 
    });
    const aspectRatio = ratioKey ? knownRatios[ratioKey] : '1:1';
 
    const maxDim = Math.max(width, height);
    let imageSize = '1K';
    if (maxDim <= 1024) imageSize = '1K';
    else if (maxDim <= 2048) imageSize = '2K';
    else if (maxDim <= 4096) imageSize = '4K';
    else imageSize = '4K';

    return { aspectRatio, imageSize };
  }

  async generate({
    prompt,
    inputFiles,
    n = 1,
    size = '1024x1024',
    extraParams = {}
  }: {
    prompt: string;
    inputFiles: string[];
    size?: string;
    n?: number;
    extraParams?: Record<string, any>;
  }): Promise<{ imageURLs?: string[]; error?: string }> {
    try {

      const model = this.genAI.getGenerativeModel({ model: this.options.model });

      const imageParts = await Promise.all(
        inputFiles.map(url => this.urlToGenerativePart(url))
      );

      const contents = [{
        role: 'user',
        parts: [
          ...imageParts,
          { text: `Generate a new image${inputFiles.length ? ' based on the provided images' : ''}: ${prompt}` }
        ]
      }];

      const { aspectRatio, imageSize } = this.mapSizeToImageConfig(size);

      const generationConfig: any = {
        candidateCount: n,
        imageConfig: { aspectRatio, imageSize },
        responseModalities: ['Image'],
      };

      Object.assign(generationConfig, this.options.extraParams, extraParams);
      generationConfig.imageConfig = { aspectRatio, imageSize, ...this.options.extraParams?.imageConfig, ...extraParams?.imageConfig };

      const result = await model.generateContent({
        contents,
        generationConfig
      });

      const images = result.response.candidates?.map(c => {
        const part = c.content.parts.find(p => p.inlineData);
        return part ? `data:${part.inlineData.mimeType};base64,${part.inlineData.data}` : null;
      }).filter(Boolean) as string[];

      if (images.length === 0) {
        const textResponse = result.response.text();
        return { error: `Model returned text instead of image: ${textResponse}` };
      }

      return { imageURLs: images };

    } catch (err) {
      return { error: err instanceof Error ? err.message : String(err) };
    }
  }
}