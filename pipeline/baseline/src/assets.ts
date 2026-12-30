import type * as THREE from 'three';
export interface AssetLibrary { model(name: string): Promise<{ scene: THREE.Object3D }>; texture(path: string, version?: string): Promise<THREE.Texture> }
