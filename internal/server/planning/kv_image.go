package planning

import (
	"strings"

	enginenames "gpuworks.ai/gpuworks/internal/engines"
	"gpuworks.ai/gpuworks/internal/server/deploy"
	"gpuworks.ai/gpuworks/internal/server/store"
)

// ImageRefReader is the read a launch needs to find its image's catalog row;
// *store.Store satisfies it.
type ImageRefReader interface {
	ResolveImageMetadata(ref string) (*store.Image, error)
}

// ImageLaunchFacts reads the native KV offload support (ADR 0098) and engine
// release of the selected image from the same catalog row.
func ImageLaunchFacts(images ImageRefReader, ref string) (deploy.ImageKVOffload, string) {
	return lookupCatalogImage(images, ref).launchFacts()
}

// catalogImageLookup is one read of a launch's image from the catalog. A
// launch plan needs several facts of the row (its size, its node cache
// record, its KV offload declaration) and reads it once for all of them.
type catalogImageLookup struct {
	ref   string
	image *store.Image
}

func lookupCatalogImage(images ImageRefReader, ref string) *catalogImageLookup {
	lookup := &catalogImageLookup{ref: strings.TrimSpace(ref)}
	if images == nil || lookup.ref == "" {
		return lookup
	}
	if row, err := images.ResolveImageMetadata(lookup.ref); err == nil {
		lookup.image = row
	}
	return lookup
}

// row is the catalog row the lookup read, nil when it read none: the catalog
// has no such image, or the plan had no store to read it from.
func (l *catalogImageLookup) row() *store.Image {
	if l == nil {
		return nil
	}
	return l.image
}

func (l *catalogImageLookup) sizeBytes() int64 {
	if row := l.row(); row != nil && row.SizeBytes > 0 {
		return row.SizeBytes
	}
	return 0
}

func (l *catalogImageLookup) launchFacts() (deploy.ImageKVOffload, string) {
	if l == nil || l.image == nil {
		return deploy.ImageKVOffload{}, ""
	}
	return deploy.ImageKVOffload{
		Image:         l.ref,
		MemoryTier:    enginenames.KVTierSupport(l.image.KVMemoryTier),
		DiskTier:      enginenames.KVTierSupport(l.image.KVDiskTier),
		NeedsHMAOff:   l.image.KVNeedsHMAOff,
		DiskMinKernel: l.image.KVDiskMinKernel,
	}, l.image.EngineVersion
}
