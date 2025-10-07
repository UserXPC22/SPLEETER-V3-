from spleeter.separator import Separator
import os

def test_pretrained():
    print("🔄 Testing with pretrained Spleeter model...")
    
    try:
        # Use a pretrained model first to test if Spleeter works at all
        separator = Separator('spleeter:4stems-16kHz')
        
        input_audio = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/thescriptman.mp3"
        output_dir = "C:/Xavier Paul (School Works)/Computer Science/3rd year/THESIS/test_separated"
        
        print("🔄 Separating with pretrained model...")
        separator.separate_to_file(
            input_audio,
            output_dir
        )
        
        print("✅ Pretrained model separation complete!")
        
        # Check what files were created
        if os.path.exists(output_dir):
            files = os.listdir(output_dir)
            print(f"✅ Created files: {files}")
        else:
            print("❌ No output directory created")
            
    except Exception as e:
        print(f"❌ Error with pretrained model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pretrained()

